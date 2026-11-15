use std::{collections::VecDeque, sync::Arc};

use burn::{
    backend::{Wgpu, wgpu},
    module::Module,
    record::{BinFileRecorder, FullPrecisionSettings},
};
use chess::{Action, Board, ChessMove};

use crate::{
    model::model::{Model, TEMPORAL_BOARDS},
    play::chess_game::ChessGame,
    training::{
        self,
        mcts::SampleInf,
        selfplay_evaluator::{EvalAgentAPI, EvaluationAgent},
    },
};

///For all your serious gaming needs
pub struct GamingManager {
    eval_agent_api: Arc<tokio::sync::Mutex<EvalAgentAPI<Wgpu>>>,
    runtime: tokio::runtime::Runtime,
}

pub struct Game {
    //Game and tree should be kept in sync
    buffer: VecDeque<chess::Board>,
    game: chess::Game,
    tree: training::mcts::Tree<ChessGame<Wgpu>>,
}

impl Game {
    pub fn current_board(&self) -> Board {
        self.game.current_position()
    }
    pub fn export(&self) -> String {
        self.game
            .actions()
            .iter()
            .filter_map(|m| {
                if let Action::MakeMove(m) = m {
                    Some(m.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
    pub fn game_over(&self) -> Option<chess::GameResult> {
        self.game.result()
    }
    pub fn new() -> Self {
        Self {
            buffer: vec![chess::Board::default(); TEMPORAL_BOARDS].into(),
            game: chess::Game::new(),
            tree: training::mcts::Tree::new(ChessGame::default()),
        }
    }
    pub fn from_pos(pos: Board) -> Self {
        Self {
            buffer: vec![pos; TEMPORAL_BOARDS].into(),
            game: chess::Game::new_with_board(pos),
            tree: training::mcts::Tree::new(ChessGame::new_base(pos, [pos; TEMPORAL_BOARDS - 1])),
        }
    }
    ///Gets the best followup bot move and plays it
    pub async fn do_bot_move(
        &mut self,
        eval_agent_api: &Arc<tokio::sync::Mutex<EvalAgentAPI<Wgpu>>>,
        rounds: usize,
    ) -> Option<chess::ChessMove> {
        let followup_node = self
            .tree
            .run_rounds(rounds, eval_agent_api.to_owned(), 0.0)
            .await?;

        let m = followup_node.game.m?;
        assert!(self.try_input_move(m));
        Some(m)
    }

    pub async fn sample_rounds(
        &mut self,
        eval_agent_api: &Arc<tokio::sync::Mutex<EvalAgentAPI<Wgpu>>>,
        rounds: usize,
    ) -> Option<SampleInf<Wgpu>> {
        self.tree
            .run_rounds(rounds, eval_agent_api.to_owned(), 0.0)
            .await
    }

    ///Tries to play the given move, returns false if the move was illegal, true otherwise
    pub fn try_input_move(&mut self, m: chess::ChessMove) -> bool {
        if self.game.make_move(m) {
            let current_position = self.current_position();
            self.buffer.push_back(current_position);
            self.buffer.pop_front();
            assert_eq!(self.buffer.len(), TEMPORAL_BOARDS);
            let game_node = ChessGame::new_base(
                current_position,
                self.buffer
                    .iter()
                    .take(TEMPORAL_BOARDS - 1)
                    .cloned()
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap(),
            );
            self.tree.move_onto(game_node);
            true
        } else {
            false
        }
    }
    pub fn current_position(&self) -> chess::Board {
        self.game.current_position()
    }

    pub fn game_mut(&mut self) -> &mut chess::Game {
        &mut self.game
    }
}

impl GamingManager {
    ///Sets up and starts an async evaluation agent in the background
    pub fn new(model_path: &str) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let device = wgpu::WgpuDevice::default();
        let ai = Model::<burn::backend::Wgpu>::new(&device);
        let ai = ai
            .load_file(
                model_path,
                &BinFileRecorder::<FullPrecisionSettings>::new(),
                &device,
            )
            .unwrap();
        let (eval_agent, eval_agent_api) = EvaluationAgent::new(ai);
        runtime.spawn(async move {
            eval_agent.run().await;
        });
        Self {
            eval_agent_api,
            runtime,
        }
    }

    pub fn eval_agent_api(&self) -> &Arc<tokio::sync::Mutex<EvalAgentAPI<Wgpu>>> {
        &self.eval_agent_api
    }

    pub fn runtime(&self) -> &tokio::runtime::Runtime {
        &self.runtime
    }
}
