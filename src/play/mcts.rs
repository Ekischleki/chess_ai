use std::{cell::RefCell, rc::Rc};

use burn::tensor::ElementComparison;

use crate::play::game::{Game, TerminalStatus};

pub struct Tree<G: Game> {
    root_node: Rc<RefCell<Node<G>>>,
}

const C_PUCT: f32 = 2.0;


impl<G: Game + Eq> Tree<G> {
    //Moves the tree onto the game node. Returns true if the node has already been searched and you can save some calculations, otherwise false
    pub fn move_onto(&mut self, game: G) -> bool {
        let root = self.root_node.borrow();
        let c = match &root.children {
            None => {
                drop(root);
                self.root_node = Rc::new(RefCell::new(Node { game, value: 0.0, visits: 0, terminal_status: TerminalStatus::Ongoing, children: None }));
                return false;
            }
            Some(c) => c
        };
        
        match c.iter().filter(|f| f.borrow().node.borrow().game.eq(&game)).next().cloned() {
            Some(s) => {
                drop(root);
                self.root_node = s.borrow().node.to_owned();
                true
            }
            None => {
                drop(root);
                self.root_node = Rc::new(RefCell::new(Node { game, value: 0.0, visits: 0, terminal_status: TerminalStatus::Ongoing, children: None }));
                false
            }
        }
    }
}

impl<G: Game> Tree<G> {
    pub fn root(&self) -> Rc<RefCell<Node<G>>> {
        self.root_node.clone()
    }
    pub fn new(g: G) -> Self {
        Self { root_node: Rc::new(RefCell::new(Node {children: None, game: g, value: 0.0, visits: 0, terminal_status: TerminalStatus::Ongoing})) }
    }

    pub fn run_rounds(&mut self, rounds: usize, model: &G::Model) -> Option<Rc<RefCell<Node<G>>>> {
        loop {
            self.round(model);
            if let Some(c) = &self.root_node.borrow().children {
                if c.iter().any(|c| c.borrow().visit_count > rounds) {
                    break;
                }
            }
        }
        self.get_best_follow()
    }

    pub fn get_best_follow(&self) -> Option<Rc<RefCell<Node<G>>>> {
        for n in self.root_node.borrow().children.as_ref().unwrap() {
            let n = n.borrow();
            let p = n.policy;
            let v = n.avg_value();
            let pred = n.node.borrow().value;
            let visits = n.visit_count;
            println!("Values for move: Policy: {p}, final value: {v}, predicted value: {pred}, visits: {visits}:");
            n.node.borrow().game.print_game();
            println!("----------------------");
        }
        let root_node = self.root_node.borrow();
        let best_node = root_node.children.as_ref()?.iter().max_by_key(|c| c.borrow().visit_count)?;

        Some(best_node.borrow().node.clone())
    }



    pub fn select(&mut self) -> Vec<(Rc<RefCell<Node<G>>>,  Rc<RefCell<Connection<G>>>)> {
        let mut current_node = self.root_node.clone();
        let mut path = vec![];
        while let Some(c) = &current_node.clone().borrow().children {
            let parent_visits = current_node.borrow().visits + 1;
            let (c, _ucb) = c.iter().map(|c| (c, c.borrow().ucb(parent_visits, path.is_empty()))).max_by(|a, b| a.1.cmp(&b.1)).unwrap();
            path.push((current_node.clone(), c.clone()));
            current_node = c.borrow().node.clone(); 
        }
        return path;
    }
    pub fn round(&mut self, model: &G::Model) {
        let s = self.select();

        //Expand
        let mut value = {
            match s.last() {
                Some(s) => {
                    let binding = s.1.borrow();
                    let mut expand_node = binding.node.borrow_mut();
                    assert!(expand_node.children.is_none());
                    expand_node.expand(model)
                }
                None => {
                    self.root_node.borrow_mut().expand(model)
                }
            }
            
        };

        //Backprop
        //value = value * -1.0;

        for (n, c) in s.into_iter().rev() {
            value = value * -1.0;

            let mut n = n.borrow_mut();
            let mut c = c.borrow_mut();

            n.visits += 1;
            c.update_value(value);
            if n.visits == 500 {
                drop(c);
                //n.temperature(1.5, 1.0 / 500.0);
            }
        }
    }
}


pub struct Connection<G: Game> {
    pub node: Rc<RefCell<Node<G>>>,
    pub policy: f32,
    pub value_sum: f32,
    pub visit_count: usize
}

impl<G: Game> Connection<G> {
    pub fn update_value(&mut self, vn: f32) {
        self.value_sum += vn;
        self.visit_count += 1;
    }
    pub fn avg_value(&self) -> f32 {
        if self.visit_count == 0 {0.0} else {self.value_sum / self.visit_count as f32}
    }
    pub fn ucb(&self, parent_visits: usize, is_root_child: bool) -> f32 {
        if is_root_child && self.visit_count < 15 {
            return 999.0;
        }
        self.avg_value() + C_PUCT * self.policy * ((parent_visits as f32).sqrt() / (1 + self.visit_count) as f32)
    }
}

pub struct Node<G: Game> {
    pub game: G,
    pub value: f32,
    pub visits: usize,
    pub terminal_status: TerminalStatus,
    pub children: Option<Vec<Rc<RefCell<Connection<G>>>>>,
}    



impl<G: Game> Node<G> {
    pub fn temperature(&mut self, t: f32, epsilon: f32) {
        //println!("Apply temperature");
        let t = 1.0 / t;
        let mut p_sum = 0.0;
        let c = match self.children.as_ref() {
            Some(c) => c,
            None => return
        }; 
        for p in c {
            let mut p = p.borrow_mut();
            p.policy = p.policy.max(epsilon).powf(t);
            p_sum += p.policy;
        }
        for p in c {
            let mut p = p.borrow_mut();
            p.policy /= p_sum;
        }
    }
    pub fn expand(&mut self, m: &G::Model) -> f32 {
        match self.terminal_status {
            TerminalStatus::Lost => return -1.0,
            TerminalStatus::Won => return 1.0,
            TerminalStatus::Draw => return 0.0,
            _ => {}
        }
        let (value, children) = self.game.expand_node(m);
        self.children = Some(children.into_iter().map(|(policy, child)| {
            let terminal_status = child.is_terminal();
            Rc::new(RefCell::new(Connection {
                node: Rc::new(RefCell::new(Node {
                    game: child,
                    value: 0.0,
                    visits: 0,
                    children: None,
                    terminal_status
                })),
                policy,
                value_sum: 0.0,
                visit_count: 0,
                
            }))
        }).collect());
        self.value = value;
        value
    }
} 