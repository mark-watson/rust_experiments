use std::process::ExitCode;

const USAGE: &str = "\
usage: rete [options] FILE.rete

Runs a Rete-based forward-chaining expert system defined in FILE.

options:
  --trace         show rule firings and fact assertions/retractions
  --wm            print the final working memory
  --stats         print Rete network statistics
  --network       print the Rete network structure
  --max-fires N   stop after N rule firings
  -h, --help      show this help";

fn main() -> ExitCode {
    let mut file = None;
    let (mut trace, mut wm, mut stats, mut network) = (false, false, false, false);
    let mut max_fires = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--trace" => trace = true,
            "--wm" => wm = true,
            "--stats" => stats = true,
            "--network" => network = true,
            "--max-fires" => match args.next().and_then(|n| n.parse().ok()) {
                Some(n) => max_fires = Some(n),
                None => {
                    eprintln!("rete: --max-fires requires a number");
                    return ExitCode::from(2);
                }
            },
            "-h" | "--help" => {
                println!("{}", USAGE);
                return ExitCode::SUCCESS;
            }
            s if s.starts_with('-') => {
                eprintln!("rete: unknown option {}\n{}", s, USAGE);
                return ExitCode::from(2);
            }
            _ if file.is_none() => file = Some(a),
            _ => {
                eprintln!("rete: only one input file is supported\n{}", USAGE);
                return ExitCode::from(2);
            }
        }
    }
    let Some(file) = file else {
        eprintln!("{}", USAGE);
        return ExitCode::from(2);
    };

    let src = match std::fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rete: cannot read {}: {}", file, e);
            return ExitCode::from(1);
        }
    };

    let mut engine = match rete::load(&src) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{}: {}", file, e);
            return ExitCode::from(1);
        }
    };
    engine.trace = trace;

    if network {
        println!("--- Rete network ---");
        print!("{}", engine.network_dump());
        println!("--------------------");
    }

    let result = engine.run(max_fires);

    if wm {
        println!("--- Working memory ({} facts) ---", engine.net.wmes.len());
        for w in engine.facts() {
            println!("{}", engine.format_fact(w));
        }
    }
    if stats {
        println!("--- Statistics ---");
        println!("{}", engine.stats());
    }
    match result {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}: {}", file, e);
            ExitCode::from(1)
        }
    }
}
