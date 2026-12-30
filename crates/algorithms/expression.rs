//! Typed postfix expressions for host-side scalar parameters.
//!
//! A caller resolves operands as they are visited. The evaluator owns the stack,
//! unit rules and binary32 arithmetic. It has no graph, clock or persistence state.

use std::ops::RangeInclusive;

/// Maximum number of instructions, including operands.
pub const MAX_INSTRUCTIONS: usize = 64;

/// Units understood by the scalar evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// Absolute frames or frame intervals.
    Frames,
    /// Base-two logarithmic gain.
    Stops,
    /// A dimensionless factor.
    Ratio,
}

/// One resolved operation in source order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Instruction {
    /// Push a finite scalar in the specified unit.
    Push(Unit, f32),
    /// Add two values with matching units.
    Add,
    /// Subtract the right operand from the left in matching units.
    Sub,
    /// Multiply the left operand by a dimensionless right operand.
    Scale,
    /// Divide matching units to produce a dimensionless result.
    Ratio,
}

/// A failure at a specific instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Fewer than two operands are available.
    Underflow,
    /// The operands do not satisfy the operator's unit rule.
    IncompatibleUnits,
    /// The divisor is positive or negative zero.
    DivisionByZero,
    /// A supplied value or intermediate is not finite.
    Nonfinite,
}

/// A rejected program or a caller-provided operand error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error<E> {
    /// The instruction count is outside 1 through [MAX_INSTRUCTIONS].
    InstructionCount,
    /// The caller failed to resolve an instruction.
    Operand(E),
    /// An operation failed at this zero-based source index.
    Instruction {
        /// Position in the original program.
        index: usize,
        /// Reason for the failure.
        fault: Fault,
    },
    /// The final stack does not contain exactly one value.
    StackResult,
    /// The final unit differs from the expected one.
    ResultUnit,
    /// The final value is outside the supplied inclusive bounds.
    OutsideRange,
}

/// Validate or evaluate a typed postfix program in a single bounded pass.
///
/// The resolver is invoked once per visited instruction, in order, and stops
/// at the first failure. Binary operators pop the right operand first. Each
/// arithmetic operation uses binary32 and checks finiteness before continuing.
/// With no range, check structure, units and finite operands without arithmetic
/// and return `Ok(None)`. With an inclusive range, evaluate and return
/// `Ok(Some(value))` only when the result lies inside it.
///
/// # Errors
///
/// Returns [Error] for an invalid count, unresolved input, operator fault,
/// incorrect final stack or unit, or a result outside the requested range.
pub fn run<E>(
    count: usize,
    expected: Unit,
    range: Option<RangeInclusive<f32>>,
    mut resolve: impl FnMut(usize) -> Result<Instruction, E>,
) -> Result<Option<f32>, Error<E>> {
    if !(1..=MAX_INSTRUCTIONS).contains(&count) {
        return Err(Error::InstructionCount);
    }
    let mut stack = Vec::with_capacity(count);
    for index in 0..count {
        let op = resolve(index).map_err(Error::Operand)?;
        let (unit, value) = step(&mut stack, op, range.is_some())
            .map_err(|fault| Error::Instruction { index, fault })?;
        if !value.is_finite() {
            return Err(Error::Instruction {
                index,
                fault: Fault::Nonfinite,
            });
        }
        stack.push((unit, value));
    }
    let &[(unit, value)] = stack.as_slice() else {
        return Err(Error::StackResult);
    };
    if unit != expected {
        return Err(Error::ResultUnit);
    }
    match range {
        None => Ok(None),
        Some(bounds) if bounds.contains(&value) => Ok(Some(value)),
        Some(_) => Err(Error::OutsideRange),
    }
}

fn step(
    stack: &mut Vec<(Unit, f32)>,
    op: Instruction,
    evaluate: bool,
) -> Result<(Unit, f32), Fault> {
    if let Instruction::Push(unit, value) = op {
        return Ok((unit, value));
    }
    let (right, y) = stack.pop().ok_or(Fault::Underflow)?;
    let (left, x) = stack.pop().ok_or(Fault::Underflow)?;
    let unit = match op {
        Instruction::Add | Instruction::Sub if left == right => left,
        Instruction::Scale if right == Unit::Ratio => left,
        Instruction::Ratio if left == right => Unit::Ratio,
        _ => return Err(Fault::IncompatibleUnits),
    };
    if !evaluate {
        return Ok((unit, 0.));
    }
    let value = match op {
        Instruction::Add => x + y,
        Instruction::Sub => x - y,
        Instruction::Scale => x * y,
        Instruction::Ratio if y == 0. => return Err(Fault::DivisionByZero),
        Instruction::Ratio => x / y,
        Instruction::Push(..) => unreachable!("push handled above"),
    };
    Ok((unit, value))
}
