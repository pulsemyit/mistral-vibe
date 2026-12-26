# billing

Invoices and their totals.

Conventions:

- Amounts are `Decimal`, never `float`.
- Amounts are rounded by `billing.money.cents` and nowhere else: accounting wants
  half a cent rounded up.
- A value the caller got wrong raises `InvoiceError`.
- Public functions and methods have type hints and a one-line docstring.

Run the tests with `python -m unittest`.
