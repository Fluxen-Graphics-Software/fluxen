//! Public typed postfix expressions with no editor or backend dependencies.

use fluxen::algorithms::expression::{
    Error, Fault,
    Instruction::{Add, Push, Ratio as Divide, Scale, Sub},
    Unit::*,
    run,
};
use std::convert::Infallible;
use std::ops::RangeInclusive;

fn execute(
    code: &[fluxen::algorithms::expression::Instruction],
    unit: fluxen::algorithms::expression::Unit,
    bounds: Option<RangeInclusive<f32>>,
) -> Result<Option<f32>, Error<Infallible>> {
    run(code.len(), unit, bounds, |index| Ok(code[index]))
}

#[test]
fn ordered_arithmetic_and_unit_conversion_match_exact_values() {
    let code = [
        Push(Stops, 2.),
        Push(Stops, 0.5),
        Sub,
        Push(Frames, 3.),
        Push(Frames, 6.),
        Divide,
        Scale,
        Push(Stops, 0.25),
        Add,
    ];
    assert_eq!(execute(&code, Stops, None), Ok(None));
    assert_eq!(execute(&code, Stops, Some(-3.0..=1.)), Ok(Some(1.)));
    assert_eq!(
        execute(&code, Stops, Some(-3.0..=0.99)),
        Err(Error::OutsideRange)
    );
    assert_eq!(execute(&code, Ratio, None), Err(Error::ResultUnit));
    let zero = execute(
        &[Push(Stops, -0.), Push(Ratio, 2.), Scale],
        Stops,
        Some(-3.0..=3.),
    )
    .unwrap()
    .unwrap();
    assert_eq!(zero.to_bits(), (-0.0_f32).to_bits());
    let round = [
        Push(Stops, 16_777_216.),
        Push(Stops, 1.),
        Add,
        Push(Stops, 16_777_216.),
        Sub,
    ];
    assert_eq!(execute(&round, Stops, Some(-1.0..=1.)), Ok(Some(0.)));
}

#[test]
fn validation_defers_arithmetic_but_checks_units_and_finite_inputs() {
    for zero in [0., -0.] {
        let code = [Push(Frames, 1.), Push(Frames, zero), Divide];
        assert_eq!(execute(&code, Ratio, None), Ok(None));
        assert_eq!(
            execute(&code, Ratio, Some(0.0..=1.)),
            Err(Error::Instruction {
                index: 2,
                fault: Fault::DivisionByZero
            })
        );
    }
    let overflow = [Push(Stops, f32::MAX), Push(Ratio, 2.), Scale];
    assert_eq!(execute(&overflow, Stops, None), Ok(None));
    assert_eq!(
        execute(&overflow, Stops, Some(-3.0..=3.)),
        Err(Error::Instruction {
            index: 2,
            fault: Fault::Nonfinite
        })
    );
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            execute(&[Push(Stops, value)], Stops, None),
            Err(Error::Instruction {
                index: 0,
                fault: Fault::Nonfinite
            })
        );
    }
    for op in [Add, Sub, Scale, Divide] {
        assert_eq!(
            execute(&[Push(Stops, 1.), Push(Frames, 1.), op], Stops, None),
            Err(Error::Instruction {
                index: 2,
                fault: Fault::IncompatibleUnits
            })
        );
    }
}

#[test]
fn limits_and_first_failure_precede_later_resolution() {
    assert_eq!(execute(&[], Ratio, None), Err(Error::InstructionCount));
    let mut code = vec![Push(Ratio, 1.)];
    for _ in 0..31 {
        code.extend([Push(Ratio, 1.), Add]);
    }
    assert_eq!(execute(&code, Ratio, Some(0.0..=32.)), Ok(Some(32.)));
    code.push(Push(Ratio, 1.));
    assert_eq!(execute(&code, Ratio, None), Err(Error::StackResult));
    code.push(Add);
    assert_eq!(execute(&code, Ratio, None), Err(Error::InstructionCount));

    let mut visited = Vec::new();
    let result = run(2, Ratio, None, |index| {
        visited.push(index);
        if index == 0 {
            Ok(Add)
        } else {
            Err("missing producer")
        }
    });
    assert_eq!(visited, [0]);
    assert_eq!(
        result,
        Err(Error::Instruction {
            index: 0,
            fault: Fault::Underflow
        })
    );
    assert_eq!(
        run(1, Ratio, None, |_| Err("missing producer")),
        Err(Error::Operand("missing producer"))
    );
}
