//! Integration tests for the Rete engine.

use rete::Engine;

fn run(src: &str) -> (Engine, Vec<String>) {
    let mut e = rete::load_capturing(src).unwrap_or_else(|err| panic!("load failed: {}", err));
    e.run(Some(10_000)).unwrap_or_else(|err| panic!("run failed: {}", err));
    let out = e.capture.take().unwrap();
    (e, out)
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v
}

#[test]
fn simple_join() {
    let (_, out) = run(r#"
        schema p { name: string, parent: string = "" }
        rule gp when
            p(name: ?c, parent: ?p)
            p(name: ?p, parent: ?g & != "")
        then print(?g, ">", ?c) end
        facts {
            p(name: "a") p(name: "b", parent: "a") p(name: "c", parent: "b") p(name: "d", parent: "b")
        }
    "#);
    assert_eq!(sorted(out), vec!["a>c", "a>d"]);
}

#[test]
fn same_pattern_twice_no_duplicates() {
    // One WME enters an alpha memory feeding two levels of the same chain.
    let (_, out) = run(r#"
        schema n { v: int }
        rule pair when n(v: ?a) n(v: ?b) then print(?a, ",", ?b) end
        facts { n(v: 1) n(v: 2) }
    "#);
    assert_eq!(sorted(out), vec!["1,1", "1,2", "2,1", "2,2"]);
}

#[test]
fn same_pattern_twice_added_at_runtime() {
    let (_, out) = run(r#"
        schema n { v: int }
        schema go { }
        rule make when go() then assert n(v: 1) assert n(v: 2) end
        rule pair salience -1 when n(v: ?a) n(v: ?b) then print(?a, ",", ?b) end
        facts { go() }
    "#);
    assert_eq!(sorted(out), vec!["1,1", "1,2", "2,1", "2,2"]);
}

#[test]
fn negation_blocks_and_unblocks() {
    // `lonely` fires only once the blocker has been retracted.
    let (_, out) = run(r#"
        schema item { name: string }
        schema blocker { name: string }
        rule unblock salience 10 when ?b <- blocker(name: ?n) then
            print("removing blocker ", ?n) retract ?b end
        rule lonely when item(name: ?n) not blocker(name: ?n) then print("free ", ?n) end
        facts { item(name: "x") item(name: "y") blocker(name: "x") }
    "#);
    assert_eq!(out[0], "removing blocker x");
    assert_eq!(sorted(out[1..].to_vec()), vec!["free x", "free y"]);
}

#[test]
fn negation_removes_pending_activation() {
    // high-salience rule asserts a blocker, cancelling the other activation
    let (_, out) = run(r#"
        schema item { name: string }
        schema done { name: string }
        rule block salience 10 when item(name: ?n) then assert done(name: ?n) end
        rule unfinished when item(name: ?n) not done(name: ?n) then print("unfinished ", ?n) end
        facts { item(name: "x") }
    "#);
    assert!(out.is_empty(), "{:?}", out);
}

#[test]
fn negation_at_start_of_rule() {
    let (e, out) = run(r#"
        schema flag { }
        rule init when not flag() then assert flag() print("init") end
    "#);
    assert_eq!(out, vec!["init"]);
    assert_eq!(e.net.wmes.len(), 1);
}

#[test]
fn rule_without_conditions_fires_once() {
    let (_, out) = run(r#"
        schema x { }
        rule hello when then print("hello") end
    "#);
    assert_eq!(out, vec!["hello"]);
}

#[test]
fn constants_and_intra_tests() {
    let (_, out) = run(r#"
        schema pt { x: int, y: int, tag: symbol }
        rule diag when pt(x: ?a, y: ?a) then print("diag ", ?a) end
        rule big when pt(x: > 5, tag: hot) then print("big hot") end
        rule floaty when pt(x: >= 2.5 & <= 3) then print("floaty") end
        facts { pt(x: 3, y: 3, tag: cold) pt(x: 7, y: 1, tag: hot) pt(x: 7, y: 2, tag: cold) }
    "#);
    assert_eq!(sorted(out), vec!["big hot", "diag 3", "floaty"]);
}

#[test]
fn modify_and_salience_and_refraction() {
    let (e, out) = run(r#"
        schema counter { n: int }
        rule count when ?c <- counter(n: ?n & < 5) then modify ?c(n: ?n + 1) print(?c.n) end
        facts { counter(n: 0) }
    "#);
    assert_eq!(out, vec!["1", "2", "3", "4", "5"]);
    let facts: Vec<String> = e.facts().map(|w| e.format_fact(w)).collect();
    assert_eq!(facts, vec!["f-6 counter(n: 5)"]);
}

#[test]
fn salience_order() {
    let (_, out) = run(r#"
        schema s { }
        rule low salience -5 when s() then print("low") end
        rule high salience 5 when s() then print("high") end
        rule mid when s() then print("mid") end
        facts { s() }
    "#);
    assert_eq!(out, vec!["high", "mid", "low"]);
}

#[test]
fn duplicate_facts_ignored() {
    let (e, out) = run(r#"
        schema a { v: int }
        rule r when a(v: ?v) then print(?v) end
        facts { a(v: 1) a(v: 1) a(v: 2) }
    "#);
    assert_eq!(e.net.wmes.len(), 2);
    assert_eq!(out.len(), 2);
}

#[test]
fn test_ce_and_functions() {
    let (_, out) = run(r#"
        schema m { a: int, b: float, s: string }
        rule r when m(a: ?a, b: ?b, s: ?s) test(?a * 2 > ?b && len(?s) == 3) then
            let ?x = max(?a, 10) + 0.5
            print(upper(?s), " ", ?x, " ", str(?a) + "!", " ", ?a / 2, " ", ?a % 4)
        end
        facts { m(a: 7, b: 13, s: "abc") m(a: 1, b: 13, s: "abc") m(a: 9, b: 1, s: "toolong") }
    "#);
    assert_eq!(out, vec!["ABC 10.5 7! 3 3"]);
}

#[test]
fn halt_stops_engine() {
    let (_, out) = run(r#"
        schema t { n: int }
        rule r when t(n: ?n) then print(?n) assert t(n: ?n + 1) end
        rule stop salience 1 when t(n: 3) then halt end
        facts { t(n: 0) }
    "#);
    assert_eq!(out, vec!["0", "1", "2"]);
}

#[test]
fn node_sharing() {
    let (e, _) = run(r#"
        schema a { x: int }
        schema b { x: int }
        rule r1 when a(x: ?v) b(x: ?v) then end
        rule r2 when a(x: ?w) b(x: ?w) then end
    "#);
    assert_eq!(e.net.alphas.len(), 2);
    // root + 2 shared joins + 2 productions
    assert_eq!(e.net.nodes.len(), 5);
}

#[test]
fn retraction_cleans_all_memories() {
    let (e, out) = run(r#"
        schema a { x: int }
        schema b { x: int }
        schema kill { }
        rule seen salience 5 when a(x: ?v) b(x: ?v) then print("seen ", ?v) end
        rule cleanup when ?k <- kill() ?f <- a(x: ?v) then retract ?f end
        rule gone salience -5 when ?k <- kill() not a() then retract ?k print("all gone") end
        facts { a(x: 1) a(x: 2) b(x: 1) b(x: 2) kill() }
    "#);
    assert_eq!(sorted(out[..2].to_vec()), vec!["seen 1", "seen 2"]);
    assert_eq!(out[2], "all gone");
    let tokens: usize = e.net.nodes.iter().map(|n| n.memory.len()).sum();
    // only the root token and join tokens for b facts are left
    assert!(e.net.agenda.is_empty());
    assert_eq!(e.net.wmes.len(), 2);
    assert!(tokens <= 3, "tokens left: {}", tokens);
}

#[test]
fn compile_errors() {
    let cases = [
        ("schema a { x: int } rule r when a(y: 1) then end", "no field 'y'"),
        ("rule r when a(x: 1) then end", "unknown fact type 'a'"),
        ("schema a { x: int } rule r when a(x: > ?v) then end", "before it is bound"),
        ("schema a { x: int } rule r when a(x: 1) then print(?q) end", "unbound variable ?q"),
        ("schema a { x: int } rule r when a(x: \"s\") then end", "type mismatch"),
        ("schema a { x: int } rule r when ?f <- a() then print(?f) end", "fact address"),
        ("schema a { x: int } rule r when a() then frob end", "unknown action"),
        ("schema a { x: int } facts { a(x: 1.5) }", "type mismatch"),
    ];
    for (src, want) in cases {
        let err = rete::load(src).err().unwrap_or_else(|| panic!("expected error for {}", src));
        assert!(err.contains(want), "error {:?} should contain {:?}", err, want);
    }
}

#[test]
fn runtime_error_reported() {
    let mut e = rete::load_capturing(
        "schema a { x: int } rule r when a(x: ?v) then print(?v / 0) end facts { a(x: 1) }",
    )
    .unwrap();
    let err = e.run(None).unwrap_err();
    assert!(err.contains("division by zero"));
}

#[test]
fn examples_run() {
    for f in ["example1.rete", "example2.rete", "example3.rete"] {
        let src = std::fs::read_to_string(f).unwrap();
        let (_, out) = run(&src);
        assert!(!out.is_empty(), "{} produced no output", f);
    }
}

#[test]
fn example3_result() {
    let (_, out) = run(&std::fs::read_to_string("example3.rete").unwrap());
    assert_eq!(out.last().unwrap(), "fib(50) = 12586269025");
}
