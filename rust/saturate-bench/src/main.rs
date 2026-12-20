//! Load generator for the Saturate streaming API.
//!
//! Average latency hides everything that matters in a serving system. What a
//! user experiences is the tail, and what a GPU experiences is queueing: on a
//! single card, concurrent requests do not run in parallel, they interleave,
//! so per-request throughput falls roughly linearly with concurrency while
//! aggregate throughput plateaus. This tool measures exactly that, by holding
//! N streams open at once and timing the first token of each separately from
//! the rest.
//!
//!     cargo run --release -- --concurrency 4 --requests 20
//!
//! Written in Rust because a load generator that is itself slow, or that
//! stalls on a garbage collector, measures its own overhead instead of the
//! server's.

use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use futures_util::StreamExt;
use serde::Serialize;
use tokio::sync::Semaphore;

#[derive(Parser, Debug)]
#[command(about = "Concurrent load test for the Saturate streaming API")]
struct Args {
    /// Base URL of the API
    #[arg(long, default_value = "http://127.0.0.1:8001")]
    url: String,
    /// Requests in flight at once
    #[arg(short, long, default_value_t = 4)]
    concurrency: usize,
    /// Total requests to send
    #[arg(short, long, default_value_t = 20)]
    requests: usize,
    /// Tokens to ask for per request
    #[arg(long, default_value_t = 96)]
    max_tokens: usize,
    /// KV cache mode: fp16 or int8
    #[arg(long, default_value = "fp16")]
    kv_mode: String,
    /// Write the report here as JSON
    #[arg(long)]
    out: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct Sample {
    ttft_ms: f64,
    total_ms: f64,
    tokens: usize,
    decode_tps: f64,
    ok: bool,
}

#[derive(Serialize)]
struct Report {
    concurrency: usize,
    requests: usize,
    failures: usize,
    wall_seconds: f64,
    ttft_p50_ms: f64,
    ttft_p95_ms: f64,
    ttft_p99_ms: f64,
    total_p50_ms: f64,
    total_p95_ms: f64,
    per_stream_tps_mean: f64,
    aggregate_tps: f64,
    requests_per_second: f64,
}

const PROMPTS: [&str; 6] = [
    "Explain why decoding is limited by memory bandwidth.",
    "What does a KV cache store, and what does it cost per token?",
    "Summarise the trade-off between int4 weights and accuracy.",
    "How does speculative decoding save memory traffic?",
    "Why does a mixture of experts need a load-balancing loss?",
    "When is sliding-window attention the wrong choice?",
];

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

async fn one_request(
    client: &reqwest::Client,
    url: &str,
    prompt: &str,
    max_tokens: usize,
    kv_mode: &str,
) -> Sample {
    let body = serde_json::json!({
        "messages": [{ "role": "user", "content": prompt }],
        "max_new_tokens": max_tokens,
        "kv_mode": kv_mode,
        "temperature": 0.0
    });

    let started = Instant::now();
    let mut ttft: Option<f64> = None;
    let mut tokens = 0usize;

    let response = match client
        .post(format!("{url}/api/chat/stream"))
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => {
            return Sample { ttft_ms: 0.0, total_ms: 0.0, tokens: 0, decode_tps: 0.0, ok: false }
        }
    };

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();

    while let Some(chunk) = stream.next().await {
        let Ok(bytes) = chunk else { break };
        buffer.push_str(&String::from_utf8_lossy(&bytes));

        // Frames are separated by a blank line; keep any partial tail.
        while let Some(idx) = buffer.find("\n\n") {
            let frame: String = buffer.drain(..idx + 2).collect();
            let Some(line) = frame.lines().find(|l| l.starts_with("data:")) else { continue };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(line[5..].trim()) else {
                continue
            };
            match value.get("type").and_then(|t| t.as_str()) {
                Some("token") => {
                    if ttft.is_none() {
                        ttft = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    tokens += 1;
                }
                Some("stats") => {
                    if let Some(n) = value.get("output_tokens").and_then(|v| v.as_u64()) {
                        tokens = n as usize; // the server's exact count wins
                    }
                }
                _ => {}
            }
        }
    }

    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft.unwrap_or(total_ms);
    let decode_ms = (total_ms - ttft_ms).max(1e-3);
    Sample {
        ttft_ms,
        total_ms,
        tokens,
        decode_tps: tokens as f64 / (decode_ms / 1000.0),
        ok: tokens > 0,
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;

    if client.get(format!("{}/healthz", args.url)).send().await.is_err() {
        eprintln!("The API did not answer at {}. Start it first.", args.url);
        std::process::exit(1);
    }

    println!(
        "{} requests, {} in flight, {} tokens each, kv={}\n",
        args.requests, args.concurrency, args.max_tokens, args.kv_mode
    );

    let gate = Arc::new(Semaphore::new(args.concurrency));
    let client = Arc::new(client);
    let url = Arc::new(args.url.clone());
    let kv = Arc::new(args.kv_mode.clone());
    let wall = Instant::now();

    let mut handles = Vec::with_capacity(args.requests);
    for i in 0..args.requests {
        let (gate, client, url, kv) = (gate.clone(), client.clone(), url.clone(), kv.clone());
        let max_tokens = args.max_tokens;
        handles.push(tokio::spawn(async move {
            let _permit = gate.acquire().await.unwrap();
            let sample = one_request(&client, &url, PROMPTS[i % PROMPTS.len()], max_tokens, &kv).await;
            println!(
                "  request {:>3}  ttft {:>7.1} ms  {:>4} tok  {:>6.1} tok/s{}",
                i + 1,
                sample.ttft_ms,
                sample.tokens,
                sample.decode_tps,
                if sample.ok { "" } else { "   FAILED" }
            );
            sample
        }));
    }

    let mut samples = Vec::with_capacity(args.requests);
    for h in handles {
        samples.push(h.await?);
    }
    let wall_seconds = wall.elapsed().as_secs_f64();

    let good: Vec<&Sample> = samples.iter().filter(|s| s.ok).collect();
    let mut ttfts: Vec<f64> = good.iter().map(|s| s.ttft_ms).collect();
    let mut totals: Vec<f64> = good.iter().map(|s| s.total_ms).collect();
    ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    totals.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let total_tokens: usize = good.iter().map(|s| s.tokens).sum();
    let report = Report {
        concurrency: args.concurrency,
        requests: args.requests,
        failures: samples.len() - good.len(),
        wall_seconds,
        ttft_p50_ms: percentile(&ttfts, 50.0),
        ttft_p95_ms: percentile(&ttfts, 95.0),
        ttft_p99_ms: percentile(&ttfts, 99.0),
        total_p50_ms: percentile(&totals, 50.0),
        total_p95_ms: percentile(&totals, 95.0),
        per_stream_tps_mean: if good.is_empty() {
            0.0
        } else {
            good.iter().map(|s| s.decode_tps).sum::<f64>() / good.len() as f64
        },
        aggregate_tps: total_tokens as f64 / wall_seconds,
        requests_per_second: good.len() as f64 / wall_seconds,
    };

    println!("\n  ttft      p50 {:.1} ms   p95 {:.1} ms   p99 {:.1} ms",
             report.ttft_p50_ms, report.ttft_p95_ms, report.ttft_p99_ms);
    println!("  latency   p50 {:.1} ms   p95 {:.1} ms", report.total_p50_ms, report.total_p95_ms);
    println!("  per stream {:.1} tok/s      aggregate {:.1} tok/s",
             report.per_stream_tps_mean, report.aggregate_tps);
    println!("  {:.2} requests/s over {:.1}s, {} failed",
             report.requests_per_second, report.wall_seconds, report.failures);
    println!("\n  Run this again at concurrency 1, 2, 4 and 8. Aggregate throughput");
    println!("  flattens while per-stream throughput falls: that is the queue, not the model.");

    if let Some(path) = args.out {
        std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
        println!("\n  report written to {path}");
    }
    Ok(())
}
