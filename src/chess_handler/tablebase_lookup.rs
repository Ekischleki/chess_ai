use reqwest::Client;
use serde::Deserialize;

#[derive(Debug)]
pub enum TablebaseResult {
    Win,
    Draw,
    Loss,
    Unknown,
}

#[derive(Deserialize, Debug)]
struct TablebaseResponse {
    #[serde(default)]
    category: String, // [win, draw, loss]
    #[serde(default)]
    dtz: Option<i32>,      // distance to zero (plies till reset)
    #[serde(flatten)]
    others: serde_json::Value,
}

/// Query online Syzygy tablebase (via lichess.org API)
/// `fen` should be a valid Forsyth–Edwards Notation string, **without** the half-move/full-move counters.
/// You provide the halfmove clock (`fifty_move_counter`) and fullmove number.
pub async fn query_tablebase(
    fen: &str,
) -> anyhow::Result<TablebaseResult> {
    // Append halfmove + fullmove counters to FEN
    let url = format!("https://tablebase.lichess.ovh/standard?fen={}", fen.replace(" ", "_"));

    println!("{url}");

    let client = Client::new();
    let resp = client.get(&url).send().await?;

    if !resp.status().is_success() {
        println!("Invalid status: {:#?}", resp.status());
        return Ok(TablebaseResult::Unknown);
    }

    let tb: TablebaseResponse = resp.json().await?;

    Ok(match tb.category.as_str() {
            "win" => TablebaseResult::Win,
            "loss" => TablebaseResult::Loss,
            "draw" => TablebaseResult::Draw,
            _ => TablebaseResult::Unknown
    
        })
}
