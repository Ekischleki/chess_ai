use chess::{Board, Color, File, Piece, Rank, Square};

const BLACK_KING: char = '♔';
const BLACK_QUEEN: char = '♕';
const BLACK_ROOK: char = '♖';
const BLACK_BISHOP: char = '♗';
const BLACK_KNIGHT: char = '♘';
const BLACK_PAWN: char = '♙';

const WHITE_KING: char = '♚';
const WHITE_QUEEN: char = '♛';
const WHITE_ROOK: char = '♜';
const WHITE_BISHOP: char = '♝';
const WHITE_KNIGHT: char = '♞';
const WHITE_PAWN: char = '♟';

const BLACK_SQUARE: char = '▒';
const WHITE_SQUARE: char = '█';


pub fn get_string(board: &Board, space_pieces: bool) -> String {
    let mut rank_buffer = String::new();
    let mut board_string = String::new();
    for rank in (0..8).rev() {
        for file in 0..8 {
            let square = Square::make_square(Rank::from_index(rank), File::from_index(file));
            let piece = board.piece_on(square.clone());
            let piece_color = board.color_on(square);
            let white = (rank + file) % 2 == 1;
            match piece {
                Some(piece) => {
                    rank_buffer.push(piece_to_char(piece, piece_color.unwrap() == Color::White)); 
                    if space_pieces {
                        rank_buffer.push(' ');
                    }
                },
                None => for _ in 0..2 {rank_buffer.push(if white {WHITE_SQUARE} else {BLACK_SQUARE})},
            }
        }
        board_string.push_str(&rank_buffer);
        board_string.push('\n');
        rank_buffer.clear();
    }
    board_string
}

pub fn print_board(board: &Board, flip: bool) {
    /*
    let mut rank_buffer = String::new();
    for mut rank in 0..8 {
        if !flip {
            rank = 7 - rank;
        }
        for mut file in 0..8 {
            if flip {
                file = 7 - file;
            }
            let square = Square::make_square(Rank::from_index(rank), File::from_index(file));
            let piece = board.piece_on(square.clone());
            let piece_color = board.color_on(square);
            let white = (rank + file) % 2 == 1;
            match piece {
                Some(piece) => {rank_buffer.push(piece_to_char(piece, piece_color.unwrap() == Color::White)); rank_buffer.push(' ');},
                None => for _ in 0..2 {rank_buffer.push(if white {WHITE_SQUARE} else {BLACK_SQUARE})},
            }
        }
        println!("{}", rank_buffer);
        rank_buffer.clear();
    }
     */
    println!("{}", get_string(board, true));
}

pub fn piece_to_char(piece: Piece, white: bool) -> char {
    match piece {
        Piece::King => if white {WHITE_KING} else {BLACK_KING},
        Piece::Queen => if white {WHITE_QUEEN} else {BLACK_QUEEN},
        Piece::Rook => if white {WHITE_ROOK} else {BLACK_ROOK},
        Piece::Bishop => if white {WHITE_BISHOP} else {BLACK_BISHOP},
        Piece::Knight => if white {WHITE_KNIGHT} else {BLACK_KNIGHT},
        Piece::Pawn => if white {WHITE_PAWN} else {BLACK_PAWN}
    }
}
