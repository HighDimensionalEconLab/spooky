"""MATLAB FiPIT reference-solution export helper."""

__all__ = ["export_reference_solution"]


def export_reference_solution(*args, **kwargs):
    """Export a MATLAB `.mat` solution without eager-loading scipy/argparse."""
    from .export import export_reference_solution as _export_reference_solution

    return _export_reference_solution(*args, **kwargs)
