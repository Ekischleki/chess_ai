#![recursion_limit = "256"]

use std::io::stdin;

use chess_ai::training::stockfish_study;

use crate::training::selfplay_player::learn_path;

pub mod chess_handler;
pub mod model;
pub mod play;
pub mod training;

fn main() {
    stockfish_study::create_games();
    //let mut input = String::new();
    //println!("Enter model");
    //stdin().read_line(&mut input);
    //let model = match input.trim() {
    //    "s" => "model.bin",
    //    _ => "modelLatestNoSelfplay.bin"
    //};
    play::play::play_path("model.bin");
    let mut skip = 200000;
    learn_path("model.bin", "selfplay.data", skip);

    loop {
        training::selfplay_player::play_path("modelLatestNoSelfplay.bin", 12, 150, 30000);
        learn_path("model.bin", "selfplay.data", skip);
        skip += 30000;
    }

    //GameStream::new("/home/eki/legalstuff/database/lichess_db_standard_rated_2025-01.pgn.zst").unwrap().benchmark();
    training::train::train_from_db(
        "/home/eki/legalstuff/database/lichess_db_standard_rated_2025-01.pgn.zst",
        Some("model.bin"),
    );
}
