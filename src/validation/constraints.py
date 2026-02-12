"""Mathematical constraint validation for market dependencies."""

import re
from typing import Optional, Any
from dataclasses import dataclass
from enum import Enum

import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")
from config.settings import settings
from src.reasoning.detector import DependencyResult, DependencyType


class ConstraintOperator(str, Enum):
    """Mathematical operators for constraints."""
    GREATER_EQUAL = ">="
    LESS_EQUAL = "<="
    EQUAL = "=="
    GREATER = ">"
    LESS = "<"


@dataclass
class ParsedConstraint:
    """A parsed mathematical constraint."""
    left_side: str  # "P(A)" or "P(A) + P(B)"
    operator: ConstraintOperator
    right_side: str  # "P(B)" or "1"
    original: str


@dataclass
class ConstraintCheck:
    """Result of checking a constraint against current prices."""
    constraint: ParsedConstraint
    price_a: float
    price_b: float
    is_satisfied: bool
    violation_amount: float  # How much the constraint is violated by
    details: str


class ConstraintValidator:
    """
    Validate mathematical constraints derived from market dependencies.
    
    Takes the constraint formulas from LLM analysis and checks
    if current market prices violate them.
    """

    def __init__(
        self,
        min_violation: Optional[float] = None,
    ):
        self.min_violation = min_violation or settings.min_spread_violation

    def parse_constraint(self, constraint_str: str) -> Optional[ParsedConstraint]:
        """
        Parse a constraint string into components.
        
        Handles formats like:
        - "P(B) >= P(A)"
        - "P(A) + P(B) <= 1"
        - "P(B) > P(A)"
        
        Args:
            constraint_str: The constraint formula
            
        Returns:
            ParsedConstraint or None if unparseable
        """
        if not constraint_str:
            return None
        
        # Normalize the string
        constraint_str = constraint_str.strip()
        
        # Try different operator patterns
        operators = [
            (">=", ConstraintOperator.GREATER_EQUAL),
            ("<=", ConstraintOperator.LESS_EQUAL),
            ("==", ConstraintOperator.EQUAL),
            (">", ConstraintOperator.GREATER),
            ("<", ConstraintOperator.LESS),
        ]
        
        for op_str, op_enum in operators:
            if op_str in constraint_str:
                parts = constraint_str.split(op_str)
                if len(parts) == 2:
                    return ParsedConstraint(
                        left_side=parts[0].strip(),
                        operator=op_enum,
                        right_side=parts[1].strip(),
                        original=constraint_str,
                    )
        
        return None

    def _extract_probability_var(self, expr: str) -> Optional[str]:
        """
        Extract the variable from a probability expression.
        
        "P(A)" -> "A"
        "P(B)" -> "B"
        """
        match = re.match(r"P\((\w+)\)", expr.strip())
        if match:
            return match.group(1)
        return None

    def _evaluate_expression(
        self,
        expr: str,
        price_a: float,
        price_b: float,
    ) -> Optional[float]:
        """
        Evaluate a probability expression given prices.
        
        Args:
            expr: Expression like "P(A)", "P(B)", "P(A) + P(B)", "1"
            price_a: Price of market A
            price_b: Price of market B
            
        Returns:
            Evaluated value or None if unparseable
        """
        expr = expr.strip()
        
        # Handle simple probability
        var = self._extract_probability_var(expr)
        if var:
            if var.upper() == "A":
                return price_a
            elif var.upper() == "B":
                return price_b
        
        # Handle constants
        try:
            return float(expr)
        except ValueError:
            pass
        
        # Handle addition (P(A) + P(B))
        if "+" in expr:
            parts = expr.split("+")
            total = 0.0
            for part in parts:
                val = self._evaluate_expression(part.strip(), price_a, price_b)
                if val is None:
                    return None
                total += val
            return total
        
        # Handle subtraction
        if "-" in expr and not expr.startswith("-"):
            parts = expr.split("-", 1)
            left = self._evaluate_expression(parts[0].strip(), price_a, price_b)
            right = self._evaluate_expression(parts[1].strip(), price_a, price_b)
            if left is not None and right is not None:
                return left - right
        
        # Handle multiplication (0.95 * P(A))
        if "*" in expr:
            parts = expr.split("*")
            result = 1.0
            for part in parts:
                val = self._evaluate_expression(part.strip(), price_a, price_b)
                if val is None:
                    return None
                result *= val
            return result
        
        return None

    def check_constraint(
        self,
        constraint: ParsedConstraint,
        price_a: float,
        price_b: float,
    ) -> ConstraintCheck:
        """
        Check if a constraint is satisfied given prices.
        
        Args:
            constraint: The parsed constraint
            price_a: Current price of market A (YES)
            price_b: Current price of market B (YES)
            
        Returns:
            ConstraintCheck with results
        """
        left_val = self._evaluate_expression(constraint.left_side, price_a, price_b)
        right_val = self._evaluate_expression(constraint.right_side, price_a, price_b)
        
        if left_val is None or right_val is None:
            return ConstraintCheck(
                constraint=constraint,
                price_a=price_a,
                price_b=price_b,
                is_satisfied=True,  # Assume satisfied if we can't parse
                violation_amount=0.0,
                details=f"Could not parse constraint: {constraint.original}",
            )
        
        # Check based on operator
        is_satisfied = False
        violation_amount = 0.0
        
        if constraint.operator == ConstraintOperator.GREATER_EQUAL:
            is_satisfied = left_val >= right_val - 0.001  # Small epsilon
            violation_amount = max(0, right_val - left_val)
            
        elif constraint.operator == ConstraintOperator.LESS_EQUAL:
            is_satisfied = left_val <= right_val + 0.001
            violation_amount = max(0, left_val - right_val)
            
        elif constraint.operator == ConstraintOperator.EQUAL:
            is_satisfied = abs(left_val - right_val) < 0.01
            violation_amount = abs(left_val - right_val)
            
        elif constraint.operator == ConstraintOperator.GREATER:
            is_satisfied = left_val > right_val
            violation_amount = max(0, right_val - left_val + 0.01)
            
        elif constraint.operator == ConstraintOperator.LESS:
            is_satisfied = left_val < right_val
            violation_amount = max(0, left_val - right_val + 0.01)
        
        details = f"{constraint.left_side}={left_val:.3f} {constraint.operator.value} {constraint.right_side}={right_val:.3f}"
        
        return ConstraintCheck(
            constraint=constraint,
            price_a=price_a,
            price_b=price_b,
            is_satisfied=is_satisfied,
            violation_amount=violation_amount,
            details=details,
        )

    def validate_dependency(
        self,
        dependency: DependencyResult,
        price_a: float,
        price_b: float,
    ) -> Optional[ConstraintCheck]:
        """
        Validate a dependency result against current prices.
        
        Args:
            dependency: The dependency result from LLM
            price_a: Current price of market A
            price_b: Current price of market B
            
        Returns:
            ConstraintCheck if there's a constraint to check, None otherwise
        """
        if not dependency.is_dependent:
            return None
        
        # Parse the constraint
        constraint = None
        if dependency.constraint:
            constraint = self.parse_constraint(dependency.constraint)
        
        if not constraint:
            # Try to infer constraint from dependency type and probability factor
            constraint = self._infer_constraint(
                dependency.dependency_type,
                getattr(dependency, 'probability_factor', 1.0),
            )
        
        if not constraint:
            return None
        
        return self.check_constraint(constraint, price_a, price_b)

    def _infer_constraint(
        self,
        dependency_type: DependencyType,
        probability_factor: float = 1.0,
    ) -> Optional[ParsedConstraint]:
        """
        Infer a constraint from the dependency type.
        
        Used as fallback when LLM doesn't provide a parseable constraint.
        
        Args:
            dependency_type: Type of dependency
            probability_factor: For conditional types, the P(B|A) estimate
        """
        if dependency_type == DependencyType.SUBSET:
            return ParsedConstraint(
                left_side="P(B)",
                operator=ConstraintOperator.GREATER_EQUAL,
                right_side="P(A)",
                original="P(B) >= P(A) [inferred from subset]",
            )
        
        elif dependency_type == DependencyType.IMPLICATION:
            return ParsedConstraint(
                left_side="P(B)",
                operator=ConstraintOperator.GREATER_EQUAL,
                right_side="P(A)",
                original="P(B) >= P(A) [inferred from implication]",
            )
        
        elif dependency_type == DependencyType.MUTUAL_EXCLUSION:
            return ParsedConstraint(
                left_side="P(A) + P(B)",
                operator=ConstraintOperator.LESS_EQUAL,
                right_side="1",
                original="P(A) + P(B) <= 1 [inferred from mutual exclusion]",
            )
        
        elif dependency_type == DependencyType.CONDITIONAL:
            # P(B) >= P(A) * probability_factor
            return ParsedConstraint(
                left_side="P(B)",
                operator=ConstraintOperator.GREATER_EQUAL,
                right_side=f"P(A) * {probability_factor}",
                original=f"P(B) >= P(A) * {probability_factor} [inferred from conditional]",
            )
        
        elif dependency_type == DependencyType.INVERSE_CONDITIONAL:
            # P(B) <= 1 - P(A) * probability_factor
            return ParsedConstraint(
                left_side="P(B)",
                operator=ConstraintOperator.LESS_EQUAL,
                right_side=f"1 - P(A) * {probability_factor}",
                original=f"P(B) <= 1 - P(A) * {probability_factor} [inferred from inverse_conditional]",
            )
        
        elif dependency_type == DependencyType.TEMPORAL:
            # Legacy - treat as conditional with 0.9 probability
            return ParsedConstraint(
                left_side="P(B)",
                operator=ConstraintOperator.GREATER_EQUAL,
                right_side="P(A) * 0.9",
                original="P(B) >= P(A) * 0.9 [inferred from temporal]",
            )
        
        return None

    def find_violations(
        self,
        dependencies: list[DependencyResult],
        price_map: dict[str, float],
    ) -> list[ConstraintCheck]:
        """
        Find all constraint violations in a set of dependencies.
        
        Args:
            dependencies: List of dependency results
            price_map: Mapping of market IDs to prices
            
        Returns:
            List of ConstraintCheck objects for violations
        """
        violations = []
        
        for dep in dependencies:
            if not dep.is_dependent:
                continue
            
            price_a = price_map.get(dep.market_a_id, 0.5)
            price_b = price_map.get(dep.market_b_id, 0.5)
            
            check = self.validate_dependency(dep, price_a, price_b)
            
            if check and not check.is_satisfied and check.violation_amount >= self.min_violation:
                violations.append(check)
        
        # Sort by violation amount
        violations.sort(key=lambda v: v.violation_amount, reverse=True)
        
        return violations
