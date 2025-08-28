use std::sync::{Arc, Mutex};


use crate::play::{game::Game, mcts::Tree};

pub struct IdleEval<G: Game + Eq + Clone> {
    pub eval_api: Arc<Mutex<IdleEvalAPI<G>>>,
    tree: Tree<G>,
    model: G::Model,
}

impl<G: Game + Eq + Clone> IdleEval<G> {
    pub fn new(tree: Tree<G>, model: G::Model, eval_api: Arc<Mutex<IdleEvalAPI<G>>>) -> Self {
        Self { eval_api, tree, model }
    }
    pub fn start_eval(mut self) {
        loop {
            //println!("Running round");
            self.tree.round(&self.model);

            let mut eval_api = match self.eval_api.lock() {
                Ok(s) => s,
                Err(e) => {
                    println!("Warning: eval api mutex lock couldn't be acquired since it is probably poisoned. Communication with main thread may fail now. Error: {e}");
                    continue;
                }
            };
            if eval_api.end {
                return;
            }
            if eval_api.provide_move {
                let m = match self.tree.run_rounds(400, &self.model) {
                    Some(m) => m,
                    None => {
                        eval_api.error = Some("Error: Couldn't evaluate next move, stopping thread".into());
                        return;
                    }
                };
                eval_api.old_root = Some(self.tree.root().borrow().game.clone());
                let m = m.borrow().game.to_owned();
                self.tree.move_onto(m.to_owned());
                eval_api.m = Some(m);
                eval_api.provide_move = false;
            }
            if let Some(m) = eval_api.play_move.take() {
                eval_api.old_root = Some(self.tree.root().borrow().game.clone());
                let expected = self.tree.move_onto(m);
                println!("Expected move: {expected}");
            }
        }
    }
}

pub struct IdleEvalAPI<G: Game + Eq + Clone> {
    pub provide_move: bool,
    pub m: Option<G>,
    pub play_move: Option<G>,
    pub end: bool,
    pub error: Option<String>,
    pub old_root: Option<G>
}

impl<G: Game + Eq + Clone> Default for IdleEvalAPI<G> {
    fn default() -> Self {
        Self { provide_move: false, m: None, play_move: None, end: false, error: None, old_root: None }
    }
    
}