"""Tests for constraint validation."""

import pytest
import sys
sys.path.insert(0, "/Users/joshchou/repos/chorus")

from src.validation.constraints import (
    ConstraintValidator,
    ConstraintOperator,
    ParsedConstraint,
)
from src.reasoning.detector import DependencyResult, DependencyType


class TestConstraintParser:
    """Tests for constraint parsing."""

    def setup_method(self):
        self.validator = ConstraintValidator()

    def test_parse_greater_equal(self):
        constraint = self.validator.parse_constraint("P(B) >= P(A)")
        assert constraint is not None
        assert constraint.left_side == "P(B)"
        assert constraint.operator == ConstraintOperator.GREATER_EQUAL
        assert constraint.right_side == "P(A)"

    def test_parse_less_equal(self):
        constraint = self.validator.parse_constraint("P(A) + P(B) <= 1")
        assert constraint is not None
        assert constraint.left_side == "P(A) + P(B)"
        assert constraint.operator == ConstraintOperator.LESS_EQUAL
        assert constraint.right_side == "1"

    def test_parse_invalid(self):
        constraint = self.validator.parse_constraint("invalid constraint")
        assert constraint is None


class TestConstraintValidation:
    """Tests for constraint checking."""

    def setup_method(self):
        self.validator = ConstraintValidator(min_violation=0.01)

    def test_subset_satisfied(self):
        """P(B) >= P(A) when B=0.20, A=0.15 - satisfied."""
        constraint = ParsedConstraint(
            left_side="P(B)",
            operator=ConstraintOperator.GREATER_EQUAL,
            right_side="P(A)",
            original="P(B) >= P(A)",
        )

        check = self.validator.check_constraint(constraint, price_a=0.15, price_b=0.20)
        assert check.is_satisfied is True
        assert check.violation_amount == 0.0

    def test_subset_violated(self):
        """P(B) >= P(A) when B=0.12, A=0.15 - violated by 0.03."""
        constraint = ParsedConstraint(
            left_side="P(B)",
            operator=ConstraintOperator.GREATER_EQUAL,
            right_side="P(A)",
            original="P(B) >= P(A)",
        )

        check = self.validator.check_constraint(constraint, price_a=0.15, price_b=0.12)
        assert check.is_satisfied is False
        assert abs(check.violation_amount - 0.03) < 0.001

    def test_mutual_exclusion_satisfied(self):
        """P(A) + P(B) <= 1 when A=0.30, B=0.40 - satisfied."""
        constraint = ParsedConstraint(
            left_side="P(A) + P(B)",
            operator=ConstraintOperator.LESS_EQUAL,
            right_side="1",
            original="P(A) + P(B) <= 1",
        )

        check = self.validator.check_constraint(constraint, price_a=0.30, price_b=0.40)
        assert check.is_satisfied is True

    def test_mutual_exclusion_violated(self):
        """P(A) + P(B) <= 1 when A=0.60, B=0.50 - violated by 0.10."""
        constraint = ParsedConstraint(
            left_side="P(A) + P(B)",
            operator=ConstraintOperator.LESS_EQUAL,
            right_side="1",
            original="P(A) + P(B) <= 1",
        )

        check = self.validator.check_constraint(constraint, price_a=0.60, price_b=0.50)
        assert check.is_satisfied is False
        assert abs(check.violation_amount - 0.10) < 0.001


class TestDependencyValidation:
    """Tests for validating dependency results."""

    def setup_method(self):
        self.validator = ConstraintValidator(min_violation=0.01)

    def test_validate_subset_dependency(self):
        dep = DependencyResult(
            market_a_id="market_a",
            market_b_id="market_b",
            is_dependent=True,
            dependency_type=DependencyType.SUBSET,
            confidence=0.95,
            constraint="P(B) >= P(A)",
            reasoning="A is a subset of B",
            raw_response={},
        )

        check = self.validator.validate_dependency(dep, price_a=0.15, price_b=0.12)
        assert check is not None
        assert check.is_satisfied is False
        assert check.violation_amount > 0

    def test_validate_no_dependency(self):
        dep = DependencyResult(
            market_a_id="market_a",
            market_b_id="market_b",
            is_dependent=False,
            dependency_type=DependencyType.NONE,
            confidence=0.0,
            constraint="",
            reasoning="No dependency",
            raw_response={},
        )

        check = self.validator.validate_dependency(dep, price_a=0.15, price_b=0.12)
        assert check is None

    def test_infer_constraint_from_type(self):
        """Test that constraints can be inferred from dependency type."""
        dep = DependencyResult(
            market_a_id="market_a",
            market_b_id="market_b",
            is_dependent=True,
            dependency_type=DependencyType.MUTUAL_EXCLUSION,
            confidence=0.90,
            constraint="",  # No constraint provided
            reasoning="Mutually exclusive",
            raw_response={},
        )

        # Should infer P(A) + P(B) <= 1
        check = self.validator.validate_dependency(dep, price_a=0.60, price_b=0.50)
        assert check is not None
        assert check.is_satisfied is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
