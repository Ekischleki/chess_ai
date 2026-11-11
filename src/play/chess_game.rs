use std::collections::HashMap;

use burn::{prelude::Backend, tensor::{activation::softmax, cast::ToElement, Bool, Tensor}};
use chess::{Board, BoardStatus, ChessMove, MoveGen, Piece};

use crate::{chess_handler::{self, state_to_vec::state_to_tensor}, model::model::{Model, TEMPORAL_BOARDS}, play::{chess_printer, game::Game}};

#[derive(Debug, Clone)]
pub struct ChessGame<B: Backend> {
    phantom: std::marker::PhantomData<B>,
    pub board: chess::Board,
    pub m: Option<ChessMove>,
    pub temporal_buffer: [Board; TEMPORAL_BOARDS - 1],
    pub three_fold_counter: HashMap<u64, u8>,
    pub fifty_move_counter: u8
}

impl<B: Backend> Default for ChessGame<B> {
    fn default() -> Self {
        Self::new_base(Board::default(), [Board::default(); TEMPORAL_BOARDS - 1])
    }
}


impl<B: Backend> PartialEq for ChessGame<B> {
    fn eq(&self, other: &Self) -> bool {
        self.board == other.board
    }
}
impl<B: Backend> Eq for ChessGame<B> {}

impl<B: Backend> Game for ChessGame<B> {
    type Model = Model<B>;

    fn print_game(&self) {
        match self.m {
            Some(m) => println!("{}", m.to_string()),
            None => println!("<None>")
        }
    }
        

    fn expand_node(&self, model: &Self::Model) -> (f32, Vec<(f32, Self)>) where Self: Sized {
        let fifty_counter = self.fifty_move_counter as f32 / 50.0;
        let rep_counter = (self.get_three_fold_count() - 1) as f32 / 3.0; //Lol this used to be / 50, mb

        let mut position_tensors = Vec::with_capacity(TEMPORAL_BOARDS);
        for tb in self.temporal_buffer {
            let position_tensor = Tensor::<B, 3>::from(state_to_tensor(&tb, rep_counter, fifty_counter)).reshape([1, -1, 8, 8]);
            position_tensors.push(position_tensor);
        }
        let position_tensor = Tensor::<B, 3>::from(state_to_tensor(&self.board, rep_counter, fifty_counter)).reshape([1, -1, 8, 8]);
        position_tensors.push(position_tensor);

        let position_tensor = Tensor::<B, 4>::cat(position_tensors, 1);

        let policy_mask = Tensor::<B, 1, Bool>::from(chess_handler::policy_mask_creator::create_policy_mask(&self.board)).reshape([1, -1]);
        
        let (value_tensor, policy_tensor) = model.forward(position_tensor, policy_mask);
        let policy_tensor = softmax(policy_tensor, 1);
        let value = value_tensor.into_scalar().to_f32();
        let policy = policy_tensor.to_data().to_vec::<f32>().unwrap();
        
        self.expand_value_policy(value, policy)
    }
    
    fn is_terminal(&self) -> super::game::TerminalStatus {
        let color_black = self.board.color_combined(chess::Color::Black).0;
        let color_white = self.board.color_combined(chess::Color::White).0;
        let black_knight_count = (self.board.pieces(Piece::Knight).0 & color_black).count_ones();
        let black_bishop_count = (self.board.pieces(Piece::Bishop).0 & color_black).count_ones();
        let white_knight_count = (self.board.pieces(Piece::Knight).0 & color_white).count_ones();
        let white_bishop_count = (self.board.pieces(Piece::Bishop).0 & color_white).count_ones();
        let white_pieces = color_white.count_ones();
        let black_pieces = color_black.count_ones();

        if 
            (white_pieces == 1 && black_pieces == 1) || //Lonely kings or
            (self.board.pieces(Piece::Pawn).0 == 0 &&
            self.board.pieces(Piece::Queen).0 == 0 &&
            self.board.pieces(Piece::Rook).0 == 0 && 
            black_bishop_count + black_knight_count < 2 && //No more major pieces except a knight or a bishop. In theory you cant mate with only two knights either, but oh well
            white_bishop_count + white_knight_count < 2)
        {
            return super::game::TerminalStatus::Draw;
        }

        if self.fifty_move_counter == 50 || self.three_fold_counter.get(&self.board.get_hash()) == Some(&3) {
            return super::game::TerminalStatus::Draw;
        }
        match self.board.status() {
            BoardStatus::Checkmate => super::game::TerminalStatus::Lost,
            BoardStatus::Stalemate => super::game::TerminalStatus::Draw,
            BoardStatus::Ongoing => super::game::TerminalStatus::Ongoing,
        }
        
    }
}

unsafe impl <G: Backend> Send for ChessGame<G> {}


impl<B: Backend> ChessGame<B> {
    pub fn get_three_fold_count(&self) -> u8 {
        *self.three_fold_counter.get(&self.board.get_hash()).unwrap()
    }
    pub fn expand_value_policy(&self, value: f32, policy: Vec<f32>) -> (f32, Vec<(f32, Self)>) {
        let mut children = Vec::new();

        let move_gen = MoveGen::new_legal(&self.board);
        let mut new_temporal_buffers = self.temporal_buffer.to_vec();
        new_temporal_buffers.push(self.board.clone());
        for m in move_gen {
            let policy_idx = chess_handler::policy_mask_creator::move_to_policy_index(&m);
            let move_policy = policy[policy_idx].clamp(0.0, 1.0);
            //let move_policy = 1.0;
            children.push((move_policy, Self::new(&self.board, m, new_temporal_buffers[1..].try_into().unwrap(), self.fifty_move_counter + 1, self.three_fold_counter.clone())))
        }
        
        let value = 0.9 * value; //This makes actual mates more prominent, so the network goes for mate instead of just shuffling pieces around in a winning position
        (value, children)
    }
    pub fn new(parent_board: &chess::Board, m: ChessMove, temporal_buffer: &[Board; TEMPORAL_BOARDS - 1], mut fifty_move_counter: u8, mut three_fold_counter: HashMap<u64, u8>) -> Self {
        let board = parent_board.make_move_new(m.clone());
        *three_fold_counter.entry(board.get_hash()).or_insert(0) += 1;
        if parent_board.piece_on(m.get_source()) == Some(Piece::Pawn) || parent_board.piece_on(m.get_dest()).is_some() {
            //println!("{}", m.to_string());
            fifty_move_counter = 0;
        }
                    //chess_printer::print_board(&board);

        ChessGame {
            phantom: std::marker::PhantomData,
            board,
            m: Some(m),
            temporal_buffer: temporal_buffer.clone(),
            fifty_move_counter,
            three_fold_counter
        }
    }
    pub fn new_base(board: chess::Board, temporal_buffer: [Board; TEMPORAL_BOARDS - 1]) -> Self {
        ChessGame {three_fold_counter: HashMap::from([(board.get_hash(), 1)]),  phantom: std::marker::PhantomData, board, m: None, temporal_buffer, fifty_move_counter: 0 }
    }
}
