from __future__ import annotations


class InvoiceError(ValueError):
    """The caller gave an invoice a value it cannot have."""
