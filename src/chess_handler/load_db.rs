use std::{fs::File, io::{BufReader, Bytes, Read}, time::Instant};

use chess::{Board, ChessMove, Game};
use regex::Replacer;

const PLAYER_ELO_REGEX: &str = r#"\[WhiteElo \"(?<WhiteElo>.+)\"\]\n\[BlackElo \"(?<BlackElo>.+)\"\]"#;
const GAME_MOVE_REGEX: &str = r#"[0-9]+\. (?<Move1>[a-zA-Z0-9\+\-\=]+)(?<MoveAnnotation>[\?\!]+)? (\{.*?\} [0-9]+.{3} )?(?<Move2>[a-zA-Z0-9\+\-\=]+)?(?<Move2Annotation>[\?\!]+)?"#;
const TIME_CONTROL_REGEX: &str = r#"\[TimeControl "(?<BaseTime>.+)\+(?<AddTime>.+)"\]"#;
const TERMINATION_REGEX: &str = r#"\[Termination "(?<Reason>.+)"\]"#;

pub struct GameStream {
    stream: Bytes<zstd::Decoder<'static, BufReader<BufReader<File>>>> ,
    buffer: Vec<u8>,
    player_elo_regex: regex::Regex,
    game_move_regex: regex::Regex,
    time_control_regex: regex::Regex,
    termination_regex: regex::Regex
}


impl GameStream {
    pub fn benchmark(&mut self) {
        let mut counter: usize = 0;
        let start = Instant::now();
        loop {
            if let Ok(g) = self.read_game() {
                if g.is_none() {
                    break;
                }
            }
            counter += 1;
            if counter % 10000 == 0 {
                let elapsed = start.elapsed().as_secs_f64();
                println!("Imported {counter} games in, {}s, with a rate of {} games / second", elapsed, counter as f64 / elapsed);
            }
        }
    }
    pub fn new(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let reader = std::io::BufReader::new(file);
        //reader.read_exact(&mut [0; 4]); //Skip head
        let stream = zstd::stream::Decoder::new(reader)?.bytes();
        Ok(Self {
            stream,
            buffer: Vec::new(),
            player_elo_regex: regex::Regex::new(PLAYER_ELO_REGEX)?,
            game_move_regex: regex::Regex::new(GAME_MOVE_REGEX)?,
            time_control_regex: regex::Regex::new(TIME_CONTROL_REGEX)?,
            termination_regex: regex::Regex::new(TERMINATION_REGEX)?,
        })
    }


    pub fn read_game(&mut self) -> Result<Option<GameItem>, Box<dyn std::error::Error>> {
        let meta_string = match self.read_until_whiteline()? {
            Some(meta) => meta,
            None => return Ok(None),
        };
        //println!("Meta String: {}", meta_string);
        let game_string = self.read_until_whiteline()?;
        //println!("Game String: {}", game_string.as_ref().unwrap_or(&"".to_string()));
        let (white_elo, black_elo, base_time, termination_normal) = self.parse_meta_string(&meta_string)?;
        let mean_elo = (white_elo + black_elo) / 2;
        
        let (moves, result) = self.parse_game_string(&game_string.expect("Expected meta string to be followed by game string"))?;
        
        let end_position = moves.last().ok_or("Position didn't have moves")?.0.make_move_new(moves.last().unwrap().1.clone());
        Ok(Some(GameItem {
            moves,
            result,
            mean_elo,
            end_position,
            base_time,
            termination_normal
        }))
    }
    
    pub fn read_until_whiteline(&mut self) -> Result<Option<String>, Box<dyn std::error::Error>> {
        let mut newlines_count = 0;
        while let Some(b) = self.stream.next() {
            match b {
                Ok(byte) => {
                    if byte == b'\n' {
                        newlines_count += 1;
                        if newlines_count >= 2 {
                            // Process the buffered data
                            let game_data = String::from_utf8(self.buffer.clone())?;
                            self.buffer.clear();
                            return Ok(Some(game_data));
                        }
                    } else {
                        newlines_count = 0;
                    }
                    self.buffer.push(byte)
                },
                Err(e) => return Err(Box::new(e)),
            }

        }
        if !self.buffer.is_empty() {
            let game_data = String::from_utf8(self.buffer.clone())?;
            self.buffer.clear();
            return Ok(Some(game_data));
        }
        Ok(None)
    }

    pub fn normalize_move(mv: &str, board: &Board) -> String {
        // Check if there is an en passant square
        if let Some(ep_sq) = board.en_passant() {
            // Simplest case: PGN looks like "exd6"
            let x = mv.find("x");
            if mv.len() >= 3 && x.is_some() {
                // last two chars = target square (like "d6")
                let target = &mv[x.unwrap() + 1..= x.unwrap() + 2];
                let ep_target = ep_sq.forward(board.side_to_move()).unwrap().to_string();

                if target.eq_ignore_ascii_case(&ep_target) {
                    // Yep, this is an en passant capture
                    /* 
                    let move_start = &mv[..x.unwrap()];
                    let ep_square = ep_sq.to_string();
                    let move_rest = &mv[x.unwrap() + 3..];
                    */
                    return format!("{} e.p.", mv);
                }
            }
        }
        mv.to_string()
    }

    pub fn parse_game_string(&self, game_string: &str) -> Result<(Vec<(Board, ChessMove)>, GameResult), Box<dyn std::error::Error>> {
        let game_string = game_string.trim();
        //println!("{}", game_string);
        let game_result = if game_string.ends_with("1-0") {
            GameResult::WhiteWin
        } else if game_string.ends_with("0-1") {
            GameResult::BlackWin
        } else if game_string.ends_with("1/2-1/2") {
            GameResult::Draw
        } else {
            return Err("Invalid game result".into());
        };
        let mut moves = Vec::new();
        let re = &self.game_move_regex;
        let caps = re.captures_iter(game_string);
        for cap in caps {
            let move1 = cap.name("Move1").expect("Expect Move1 group, since its not optional").as_str();
            moves.push(move1);
            if let Some(move2) = cap.name("Move2") {
                let move2 = move2.as_str();
                if move2.chars().next().is_some_and(|c| !c.is_ascii_digit()) { //Currently our regex also matches the game result which is either 1-0, 0-1, or 1/2-1/2, but not a valid move. 
                    moves.push(move2);
                }
            }
        }
        let mut board_moves= Vec::with_capacity(moves.len());
        let mut board = Board::default();
        let mut enpassant_fix_bdg;
        let mut promotion_fix_bdg;
        for mut m in moves {
            if let Some(ep_square) = board.en_passant() {
                //println!("En passant file: {:?}, ep rank {:?}", ep_square.get_file(), ep_square.get_rank());
                enpassant_fix_bdg = Self::normalize_move(&m, &board);
                m = &enpassant_fix_bdg;
            }
            if m.contains('=') {
                promotion_fix_bdg = m.replace('=', "");
                m = &promotion_fix_bdg;
            }
            if m.contains("O-O") && m.ends_with(|c: char| c == '#' || c == '+') {
                m = &m[..m.len() - 1]; // Remove the check or checkmate symbol
            }
            let chess_move = ChessMove::from_san(&board, m).expect("Expected valid move");
            let new_board = board.make_move_new(chess_move);
            board_moves.push((board, chess_move));
            board = new_board;
        }

        Ok((board_moves, game_result))

    }
    pub fn parse_meta_string(&self, meta_string: &str) -> Result<(usize, usize, usize, bool), Box<dyn std::error::Error>> {
        let re = &self.player_elo_regex;
        let caps = re.captures(meta_string).ok_or("No captures found")?;
        let mut white_elo = caps.name("WhiteElo").ok_or("No WhiteElo found")?.as_str();
        let mut black_elo = caps.name("BlackElo").ok_or("No BlackElo found")?.as_str();
        if white_elo == "?" {
            white_elo = black_elo; //Elo heuristic
        } else if black_elo == "?" {
            black_elo = white_elo; //Elo heuristic
        }
        let white_elo: usize = white_elo.parse()?;
        let black_elo: usize = black_elo.parse()?;

        let caps = self.time_control_regex.captures(meta_string).ok_or("No captures found")?;
        let base_time = caps.name("BaseTime").ok_or("No time control found")?.as_str().parse()?;

        let caps = self.termination_regex.captures(meta_string).ok_or("No captures found")?;

        let termination_normal = caps.name("Reason").ok_or("No termination reason found")?.as_str() == "Normal";

        Ok((white_elo, black_elo, base_time, termination_normal))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GameResult{
    WhiteWin,
    BlackWin,
    Draw,
}

impl GameResult {
    pub fn is_decisive(&self) -> bool {
        match self {
            Self::Draw => false,
            _ => true,
        }
    }
}
#[derive(Debug, Clone)]
pub struct GameItem {
    pub moves: Vec<(Board, ChessMove)>,
    pub result: GameResult,
    pub mean_elo: usize,
    pub end_position: Board,
    pub base_time: usize,
    pub termination_normal: bool,
}

