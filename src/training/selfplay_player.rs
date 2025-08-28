use std::{fmt::Write, sync::Arc, thread, time::Duration};

use burn::{prelude::Backend, train};
use chess::{Board, BoardStatus, ChessMove, Color, GameResult, Piece};
use tokio::{fs::File, io::{self, AsyncWrite, AsyncWriteExt, BufWriter}, sync::Mutex};

use crate::{model::model::{Model, TEMPORAL_BOARDS}, play::{chess_game::ChessGame, game::{Game, TerminalStatus}, mcts::Tree}, training::{self, selfplay_evaluator::{self, EvalAgentAPI}}};

pub struct SelfPlayer<B: Backend> {
    pub evaluator_api: Arc<Mutex<EvalAgentAPI<B>>>, //Is this even an api? idk 😔
    games: Vec<Tree<ChessGame<B>>>, //OMG YOU HAVE GAMES ON YOUR PHONE???? CAN I PWLAII???? 
}

impl<B:Backend> SelfPlayer<B> {
    pub fn play_games(self, num: usize) {
        
        for _ in 0..num {
            
        }
    }
}

pub struct TrainSample {
    position: Board,
    policy_distribution: Vec<(ChessMove, f32)>,
    winner: i8
}

impl TrainSample {
    pub async fn write_to(&self, stream: &mut (impl AsyncWrite + Unpin)) -> Result<(), io::Error> {
        //Train Sample header ;3
        stream.write_i8(0x69).await?;

        let position_string = self.position.to_string();
        let position_bytes = position_string.as_bytes();

        stream.write_u16(position_bytes.len() as u16).await?;
        stream.write_all(position_bytes).await?;

        //I think the maximum number of chess move on a board is 400? we should def be good with 2^16 tho
        stream.write_u16(self.policy_distribution.len() as u16).await?;
        for (m, policy) in &self.policy_distribution {
            stream.write_u8(m.get_source().to_int()).await?;
            stream.write_u8(m.get_dest().to_int()).await?;
            let promotion_index = match m.get_promotion() {
                None => 0,
                Some(p) => p.to_index() as u8 + 1 //We could in theory drop the + 1 since index 0 is reserved for pawn pieces and you cant promote to a pawn
            };
            stream.write_u8(promotion_index).await?;
            stream.write_f32(*policy).await?;
        }
        stream.write_i8(self.winner).await?;
        Ok(())
    }
}

//Will result in around 400 new evaluations per move, since old evaluations from the previous nodes are reused
const MCTS_ROUNDS: usize = 550;

pub fn temperature_scheduler(plies: usize) -> f32 {
    (3.0 / (1.0 + (0.7 * plies as f32 - 20.0).exp())).max(0.2)
}

pub async fn play_game<B: Backend>(api: Arc<Mutex<EvalAgentAPI<B>>>) -> Vec<TrainSample> {
    let mut res = Vec::with_capacity(10);
    let mut game = Board::default();
    let mut mcts = training::mcts::Tree::new(ChessGame::<B>::new_base(game, [game; TEMPORAL_BOARDS - 1]));
    let mut half_moves = 0;
    while mcts.root().read().unwrap().game.is_terminal() == TerminalStatus::Ongoing {
        let temperature = temperature_scheduler(half_moves);
        let next_board = mcts.run_rounds(MCTS_ROUNDS, api.clone(), temperature).await.unwrap();
        game = next_board.read().unwrap().game.board;

        let root = mcts.root();
        let root = root.read().unwrap();

        let root_visits = root.visits as f32;
        let policy_distribution = root.children.as_ref().unwrap().iter().map(|c| {
            let c = c.read().unwrap();
            (c.node.read().unwrap().game.m.unwrap(), c.visit_count as f32 / root_visits)
        }).collect();
        res.push(TrainSample { position: game, policy_distribution, winner: 0 });
        half_moves += 1;
    }

    //We now need to fix the winner 
    let winner_white = match game.status() { //1 if White won, -1 if black won, 0 if it was a draw
        BoardStatus::Checkmate => if game.side_to_move() == Color::White {-1} else { 1 },
        _ => 0
    };
    for game in &mut res {
        game.winner = winner_white * if game.position.side_to_move() == Color::Black {-1} else {1}
    }
    res
}


pub fn start_selfplay<B: Backend>(threads: usize, concurrent_games: usize, model: Model<B>) {
    //Two threads, sitting in a hot tub, five feet apart cus theyre not gay
    let pool = tokio::runtime::Builder::new_multi_thread().worker_threads(threads).build().unwrap();
    let (selfplay_evaluator, api) = selfplay_evaluator::EvaluationAgent::new(model);
    pool.spawn(selfplay_evaluator.run());

    //let games = vec![];
    let mut tasks = Vec::with_capacity(threads);
    for _ in 0..concurrent_games {
        tasks.push(pool.spawn(play_game(api.clone())));
    }

    pool.block_on(async {
        let file_handle = File::open("./selfplay.data").await.unwrap();
        let mut writer = BufWriter::new(file_handle);
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let mut train_results = vec![];
            let mut distilled_tasks = Vec::with_capacity(tasks.len()); //We distill still running tasks and replace finished ones by new tasks 
            for task in tasks {
                if task.is_finished() {
                    //Collect training data and respawn task
                    match task.await {
                        Ok(mut o) => train_results.append(&mut o),
                        Err(e) => println!("Training sample failed to generate: {e}")
                    }
                    distilled_tasks.push(pool.spawn(play_game(api.clone())));
                } else {
                    distilled_tasks.push(task);
                }
            }
            tasks = distilled_tasks;

            //We have collected our training data, it is time to write it to disk so we dont fill up our memory too much

            for res in train_results {
                if let Err(e) = res.write_to(&mut writer).await {
                    println!("Couldn't write training sample to file: {e}")
                }
            }
            if let Err(e) = writer.flush().await {
                println!("Couldn't flush writer: {e}")
            }
        }
    });

    

}