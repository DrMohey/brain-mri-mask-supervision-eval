"""Test-independent, lexicographic selection: max val patient F1, then min val CE."""
import math
POLICY_VERSION='patient_macro_f1_then_validation_ce_v2'

def checkpoint_decision(current_f1, current_ce, best_f1, best_ce,
                        f1_tol=1e-5, ce_tol=1e-6):
    """Return a selection reason or None.

    A tie in patient macro-F1 may be resolved by *lower VALIDATION CE only*.
    Dice is diagnostic; test metrics are never used to pick a checkpoint.
    """
    if not (math.isfinite(current_f1) and math.isfinite(current_ce)):
        raise ValueError('Non-finite validation metric')
    if not 0 <= current_f1 <= 1 or current_ce < 0:
        raise ValueError('Validation metrics out of range')
    if f1_tol < 0 or ce_tol < 0:
        raise ValueError('Tolerances must be non-negative')
    if best_f1 is None:
        return 'first_checkpoint'
    if current_f1 > best_f1+f1_tol:
        return 'higher_patient_f1'
    if abs(current_f1-best_f1) <= f1_tol and current_ce < best_ce-ce_tol:
        return 'tied_f1_lower_val_ce'
    return None
