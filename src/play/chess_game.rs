use burn::{prelude::Backend, tensor::{activation::softmax, cast::ToElement, Bool, Tensor}};
use chess::{BoardStatus, ChessMove, MoveGen};

use crate::{chess_handler::{self, state_to_vec::state_to_tensor}, model::model::Model, play::game::Game};

#[derive(Debug, Clone)]
pub struct ChessGame<B: Backend> {
    phantom: std::marker::PhantomData<B>,
    pub board: chess::Board,
    pub m: Option<ChessMove>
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
        
        let position_tensor = Tensor::<B, 3>::from(state_to_tensor(&self.board, 0.0, 0.0)).reshape([1, -1, 8, 8]);
        let policy_mask = Tensor::<B, 1, Bool>::from(chess_handler::policy_mask_creator::create_policy_mask(&self.board)).reshape([1, -1]);
        
        let (value_tensor, policy_tensor) = model.forward(position_tensor, policy_mask);
        let policy_tensor = softmax(policy_tensor, 1);
        let value = value_tensor.into_scalar().to_f32();
        let policy = policy_tensor.to_data().to_vec::<f32>().unwrap();
        
        let mut children = Vec::new();

        let move_gen = MoveGen::new_legal(&self.board);
        for m in move_gen {
            let policy_idx = chess_handler::policy_mask_creator::move_to_policy_index(&m);
            let move_policy = policy[policy_idx];
            children.push((move_policy, Self::new(&self.board, m)))
        }
        
        
        (value, children)
    }
    
    fn is_terminal(&self) -> super::game::TerminalStatus {
        match self.board.status() {
            BoardStatus::Checkmate => super::game::TerminalStatus::Lost,
            BoardStatus::Stalemate => super::game::TerminalStatus::Draw,
            BoardStatus::Ongoing => super::game::TerminalStatus::Ongoing,
        }
    }
}


impl<B: Backend> ChessGame<B> {
    pub fn new(parent_board: &chess::Board, m: ChessMove) -> Self {
        ChessGame {
            phantom: std::marker::PhantomData,
            board: parent_board.make_move_new(m.clone()),
            m: Some(m)
        }
    }
    pub fn new_base(board: chess::Board) -> Self {
        ChessGame { phantom: std::marker::PhantomData, board, m: None }
    }
}
