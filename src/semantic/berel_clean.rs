//! BEREL's independent inference cleaner. HTML5 names/reference corrections are
//! generated from CPython's `html` tables; see BEREL_HTML5_NOTICE.txt.
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

#[derive(Deserialize)]
struct Entities {
    named: HashMap<String, String>,
    invalid_refs: HashMap<String, String>,
    invalid_points: HashSet<u32>,
}

fn entities() -> &'static Entities {
    static TABLE: OnceLock<Entities> = OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str(include_str!("berel_html5.json")).expect("HTML5 tables")
    })
}

fn unescape(text: &str) -> String {
    let table = entities();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        if let Some(numeric) = tail.strip_prefix('#') {
            let (digits, radix, prefix) = match numeric
                .strip_prefix('x')
                .or_else(|| numeric.strip_prefix('X'))
            {
                Some(d) => (d, 16u32, 2usize),
                None => (numeric, 10u32, 1usize),
            };
            let end = digits
                .bytes()
                .take_while(|c| {
                    if radix == 16 {
                        c.is_ascii_hexdigit()
                    } else {
                        c.is_ascii_digit()
                    }
                })
                .count();
            if end > 0 {
                let mut value = 0u32;
                for c in digits[..end].chars() {
                    value = value
                        .checked_mul(radix)
                        .and_then(|v| v.checked_add(c.to_digit(radix).unwrap()))
                        .unwrap_or(u32::MAX);
                }
                let consumed = prefix + end + usize::from(digits[end..].starts_with(';'));
                if let Some(replacement) = table.invalid_refs.get(&value.to_string()) {
                    out.push_str(replacement);
                } else if value > 0x10ffff || (0xd800..=0xdfff).contains(&value) {
                    out.push('\u{fffd}');
                } else if !table.invalid_points.contains(&value) {
                    out.push(char::from_u32(value).unwrap());
                }
                rest = &tail[consumed..];
                continue;
            }
        } else {
            let mut end = 0;
            for (count, (offset, c)) in tail.char_indices().enumerate() {
                if count >= 32
                    || matches!(c, '\t' | '\n' | '\u{000c}' | ' ' | '<' | '&' | '#' | ';')
                {
                    break;
                }
                end = offset + c.len_utf8();
            }
            if end > 0 {
                if tail[end..].starts_with(';') {
                    end += 1;
                }
                let candidate = &tail[..end];
                let mut matched = None;
                for boundary in candidate
                    .char_indices()
                    .map(|(i, _)| i)
                    .chain(std::iter::once(candidate.len()))
                    .rev()
                {
                    if boundary < 2 {
                        continue;
                    }
                    if let Some(value) = table.named.get(&candidate[..boundary]) {
                        matched = Some((boundary, value));
                        break;
                    }
                }
                if let Some((boundary, value)) = matched {
                    out.push_str(value);
                    out.push_str(&candidate[boundary..]);
                } else {
                    out.push('&');
                    out.push_str(candidate);
                }
                rest = &tail[end..];
                continue;
            }
        }
        out.push('&');
        rest = tail;
    }
    out.push_str(rest);
    out
}

pub(super) fn clean(text: &str) -> String {
    let mut no_tags = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('<') {
        no_tags.push_str(&rest[..i]);
        if let Some(j) = rest[i..].find('>') {
            no_tags.push(' ');
            rest = &rest[i + j + 1..];
        } else {
            no_tags.push_str(&rest[i..]);
            rest = "";
            break;
        }
    }
    no_tags.push_str(rest);
    let decoded = unescape(&no_tags);
    let mut out = String::with_capacity(decoded.len());
    let mut whitespace = false;
    for mut c in decoded.nfkc() {
        if matches!(
            c,
            '\u{0591}'
                ..='\u{05bd}'
                    | '\u{05bf}'
                    | '\u{05c1}'
                    | '\u{05c2}'
                    | '\u{05c4}'
                    | '\u{05c5}'
                    | '\u{05c7}'
        ) {
            continue;
        }
        c = match c {
            '־' => ' ',
            '״' => '"',
            '׳' => '\'',
            _ => c,
        };
        if c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}') {
            whitespace = !out.is_empty();
            continue;
        }
        if whitespace {
            out.push(' ');
            whitespace = false;
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn matches_frozen_python_cleaner() {
        let cases: Vec<(String, String)> =
            serde_json::from_str(include_str!("../../tests/data/berel_clean_cases.json")).unwrap();
        for (input, expected) in cases {
            assert_eq!(super::clean(&input), expected, "{input:?}");
        }
    }
}
