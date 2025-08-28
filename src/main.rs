#![recursion_limit = "256"]

use crate::chess_handler::load_db::GameStream;

pub mod model;
pub mod chess_handler;
pub mod training;
pub mod play;

fn main() {
    let mut temp_test = vec![
        0.5,
        0.1,
        0.3,
        0.07,
        0.03,
    ];
    training::mcts::temperature(&mut temp_test, 0.2, 0.0);
    println!("{:#?}", temp_test);

    //GameStream::new("/home/eki/legalstuff/database/lichess_db_standard_rated_2025-01.pgn.zst").unwrap().benchmark();
    play::play::play_path("model.bin");
    training::train::train_from_db("/home/eki/legalstuff/database/lichess_db_standard_rated_2025-01.pgn.zst", Some("model.bin"));
}
