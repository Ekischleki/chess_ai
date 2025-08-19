use std::str::FromStr;

use burn::{module::Module, prelude::Backend, record::{BinFileRecorder, FullPrecisionSettings}};
use chess::{Board, ChessMove, Color};

use crate::{chess_handler, model::model::Model, play::{chess_game::ChessGame, chess_printer, mcts}};





pub fn play_ai<B: Backend>(ai: Model<B>) {
    let mut input_buffer = String::new();
    println!("Enter fen board string or leave empty to use default position:");
    std::io::stdin().read_line(&mut input_buffer).expect("Failed to read line");
    let input_buffer = input_buffer.trim();
    let mut game = if input_buffer.is_empty() {
        Board::default()
    } else if let Ok(board) = Board::from_str(input_buffer) {
        board
    } else {
        println!("Invalid FEN string, using default position.");
        return;
    };

    let mut tree = mcts::Tree::new(ChessGame::new_base(game.clone()) );

    let mut input_buffer = String::new();
    println!("Are you playing as white or black? (w/b)");
    std::io::stdin().read_line(&mut input_buffer).expect("Failed to read line");
    let is_white = input_buffer.trim().eq_ignore_ascii_case("w");
    if game.side_to_move() == Color::White && !is_white || game.side_to_move() == Color::Black && is_white {
        let best_game = tree.run_rounds(400, &ai).unwrap().borrow().game.clone();
        let best_move = best_game.m.clone().unwrap();
        println!("AI's best move is: {}", best_move);
        tree.move_onto(best_game);
        game = game.make_move_new(best_move);
    }
    //let m = ChessMove::from_san(&game, "e4").unwrap();
    //game = game.make_move_new(m);
    loop {
        println!("Your turn! Current board:\n{}", game.to_string());
        chess_printer::print_board(&game);
        let mut input = String::new();
        std::io::stdin().read_line(&mut input).expect("Failed to read line");
        let input = input.trim();
        let m = ChessMove::from_san(&game, input).unwrap();
        game = game.make_move_new(m);
        chess_printer::print_board(&game);
        println!("Ai predicted you'd make this move: {}", tree.move_onto(ChessGame::new_base(game.clone())));
        println!("Evaluating ai");
        let best_game = tree.run_rounds(400, &ai).unwrap().borrow().game.clone();
        let best_move = best_game.m.clone().unwrap();
        println!("AI's best move is: {}", best_move);
        tree.move_onto(best_game);
        game = game.make_move_new(best_move);
    }
}

pub fn play_path(path: &str) {
    let device = burn::backend::wgpu::WgpuDevice::default();
    let ai = Model::<burn::backend::Wgpu>::new(&device);
    let ai = ai.load_file(path, &BinFileRecorder::<FullPrecisionSettings>::new(), &device).unwrap();
    play_ai(ai);
}