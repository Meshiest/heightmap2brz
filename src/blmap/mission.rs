//! Reads the objects of a Torque mission (`.mis`) and the datablocks of its
//! scripts (`.cs`) as data. Nothing is run: functions, loops and calls are
//! skipped, and a field keeps the text it was given.

use std::collections::HashMap;

/// The most nested objects followed. Deeper ones are read as if they were
/// side by side.
const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Object {
    pub class: String,
    pub name: String,
    /// The datablock that this one copies its fields from.
    pub parent: String,
    /// The name of the group that holds it, in lower case.
    pub group: String,
    /// By name in lower case. An array's element is `name[index]`.
    pub fields: HashMap<String, String>,
}

impl Object {
    pub fn is(&self, class: &str) -> bool {
        self.class.eq_ignore_ascii_case(class)
    }

    pub fn text(&self, field: &str) -> &str {
        self.fields.get(field).map_or("", String::as_str)
    }

    /// The numbers of a field, as `sscanf` would read them. Missing ones are
    /// those of `default`.
    pub fn numbers<const N: usize>(&self, field: &str, default: [f32; N]) -> [f32; N] {
        let mut out = default;
        for (slot, word) in out.iter_mut().zip(self.text(field).split_whitespace()) {
            match word.parse::<f32>() {
                Ok(v) if v.is_finite() => *slot = v,
                _ => break,
            }
        }
        out
    }

    pub fn number(&self, field: &str, default: f32) -> f32 {
        self.numbers(field, [default])[0]
    }

    /// A whole number as a script would read it, or `None` without one. An
    /// `f32` can't hold them all.
    pub fn integer(&self, field: &str) -> Option<i32> {
        let text = self.text(field).trim_start();
        let digits = text.strip_prefix('-').unwrap_or(text);
        let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
        let value: i64 = digits[..end].parse().ok()?;
        Some(if digits.len() < text.len() { -value } else { value } as i32)
    }

    /// A field as a script's condition would take it.
    pub fn flag(&self, field: &str, default: bool) -> bool {
        match self.text(field) {
            "" => default,
            "true" => true,
            "false" => false,
            _ => self.number(field, 0.0) != 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Word(String),
    Text(String),
    Mark(char),
}

fn tokens(source: &[u8]) -> Vec<Token> {
    // Torque's files are in a one-byte encoding
    let s: Vec<char> = source.iter().map(|&b| b as char).collect();
    let mut out = vec![];
    let mut i = 0;
    while let Some(&c) = s.get(i) {
        i += 1;
        match c {
            '/' if s.get(i) == Some(&'/') => {
                while s.get(i).is_some_and(|&c| c != '\n') {
                    i += 1;
                }
            }
            '"' | '\'' => {
                let mut text = String::new();
                while let Some(&d) = s.get(i) {
                    i += 1;
                    match d {
                        '\\' => {
                            text.extend(s.get(i));
                            i += 1;
                        }
                        d if d == c => break,
                        d => text.push(d),
                    }
                }
                out.push(Token::Text(text));
            }
            c if c.is_whitespace() => {}
            c if c.is_alphanumeric() || "_.$%-~:".contains(c) => {
                let mut word = String::from(c);
                while let Some(&d) = s.get(i)
                    && (d.is_alphanumeric() || "_.$%-~:".contains(d))
                {
                    word.push(d);
                    i += 1;
                }
                out.push(Token::Word(word));
            }
            c => out.push(Token::Mark(c)),
        }
    }
    out
}

/// Every object and datablock of a script, outer ones before those in them.
pub fn objects(source: &[u8]) -> Vec<Object> {
    let tokens = tokens(source);
    let word = |i: usize| match tokens.get(i) {
        Some(Token::Word(w)) => Some(w.as_str()),
        _ => None,
    };
    let mark = |i: usize, c: char| tokens.get(i) == Some(&Token::Mark(c));
    let mut out: Vec<Object> = vec![];
    // the open blocks: an object's index, or none for any other braces
    let mut open: Vec<Option<usize>> = vec![];
    let mut i = 0;
    while i < tokens.len() {
        if word(i).is_some_and(|w| w.eq_ignore_ascii_case("function")) {
            i = skip_function(&tokens, i);
            continue;
        }
        let makes = word(i)
            .is_some_and(|w| w.eq_ignore_ascii_case("new") || w.eq_ignore_ascii_case("datablock"));
        if makes
            && let Some(class) = word(i + 1)
            && mark(i + 2, '(')
        {
            let group = open
                .iter()
                .rev()
                .flatten()
                .next()
                .map_or(String::new(), |&k| out[k].name.to_ascii_lowercase());
            let mut object = Object {
                class: class.into(),
                group,
                ..Default::default()
            };
            i += 3;
            let mut names = vec![];
            while i < tokens.len() && !mark(i, ')') {
                if let Token::Word(w) | Token::Text(w) = &tokens[i] {
                    names.extend(w.split(':').filter(|n| !n.is_empty()).map(String::from));
                }
                i += 1;
            }
            let mut names = names.into_iter();
            object.name = names.next().unwrap_or_default();
            object.parent = names.next().unwrap_or_default();
            out.push(object);
            i += 1;
            if mark(i, '{') {
                if open.len() < MAX_DEPTH {
                    open.push(Some(out.len() - 1));
                }
                i += 1;
            }
            continue;
        }
        if mark(i, '{') {
            if open.len() < MAX_DEPTH {
                open.push(None);
            }
        } else if mark(i, '}') {
            open.pop();
        } else if let Some(&Some(k)) = open.last()
            && let Some(name) = word(i)
        {
            let mut name = name.to_ascii_lowercase();
            let mut at = i + 1;
            if mark(at, '[') {
                if let Some(Token::Word(n) | Token::Text(n)) = tokens.get(at + 1) {
                    name = format!("{name}[{n}]");
                }
                at += 3;
            }
            if mark(at, '=') {
                if let Some(Token::Word(v) | Token::Text(v)) = tokens.get(at + 1) {
                    // the last one wins, as when the script runs
                    out[k].fields.insert(name, v.clone());
                    at += 2;
                }
                while at < tokens.len() && !mark(at, ';') && !mark(at, '}') {
                    at += 1;
                }
                i = at;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// The token after a function's body.
fn skip_function(tokens: &[Token], mut i: usize) -> usize {
    while i < tokens.len() && tokens[i] != Token::Mark('{') {
        i += 1;
    }
    let mut depth = 0;
    while i < tokens.len() {
        match tokens[i] {
            Token::Mark('{') => depth += 1,
            Token::Mark('}') => depth -= 1,
            _ => {}
        }
        i += 1;
        if depth == 0 {
            break;
        }
    }
    i
}

/// The scripts that a script runs with `exec("...")`, as it names them.
pub fn executed(source: &[u8]) -> Vec<String> {
    let tokens = tokens(source);
    tokens
        .windows(3)
        .filter_map(|w| match w {
            [Token::Word(f), Token::Mark('('), Token::Text(path)]
                if f.eq_ignore_ascii_case("exec") =>
            {
                Some(path.clone())
            }
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MISSION: &[u8] = br#"
        //--- OBJECT WRITE BEGIN ---
        new SimGroup(MissionGroup) {
           new Sky(Sky) { materialList = "a/b.dml"; cloudHeightPer[0] = "0.35"; };
           new SimGroup(PlayerDropPoints) {
              new SpawnSphere() { position = "95.1 -97.8 287.4"; };
           };
           new InteriorInstance() {
              position = "1 2"; rotation = "0 0 -1 90"; // a comment; with = marks
              interiorFile = "./a \"b\".dif"; showTerrainInside = "0"; locked = true;
           };
        };
        function f(%x) { if (%x) { new Item() { position = "0 0 0"; }; } }
        datablock fxLightData(Bright : Dim) { LightColor = "1 0 0"; };
        exec("./more.cs");
    "#;

    #[test]
    fn objects_come_with_their_groups_and_fields() {
        let all = objects(MISSION);
        let classes: Vec<_> = all.iter().map(|o| o.class.as_str()).collect();
        assert_eq!(
            classes,
            ["SimGroup", "Sky", "SimGroup", "SpawnSphere", "InteriorInstance", "fxLightData"]
        );
        assert_eq!(all[1].text("cloudheightper[0]"), "0.35");
        assert_eq!(all[3].group, "playerdroppoints");
        let interior = &all[4];
        assert_eq!(interior.group, "missiongroup");
        assert_eq!(interior.text("interiorfile"), "./a \"b\".dif");
        assert_eq!(interior.numbers("position", [9.0; 3]), [1.0, 2.0, 9.0]);
        assert_eq!(interior.numbers("rotation", [0.0; 4]), [0.0, 0.0, -1.0, 90.0]);
        assert!(interior.flag("locked", false) && !interior.flag("showterraininside", true));
        assert_eq!((all[5].name.as_str(), all[5].parent.as_str()), ("Bright", "Dim"));
        assert_eq!(executed(MISSION), ["./more.cs"]);
    }

    #[test]
    fn broken_scripts_are_read_as_far_as_they_go() {
        for text in ["new", "new A(", "new A() {", "}}}}", "new A() { x = ", "\"", "function", "a[", "x\\"] {
            objects(text.as_bytes());
        }
        let deep = "new A() {".repeat(5000);
        assert_eq!(objects(deep.as_bytes()).len(), 5000);
    }
}
