Add a discount to the invoices of this project.

- `Invoice` takes an optional third argument, `discount_percent`, 0 by default.
  It must be between 0 and 100, both included.
- `Invoice.discount()` returns the amount taken off the sum of the lines.
- `net()` is the amount after the discount. Tax applies to that amount.
- When there is a discount, `summary()` has one more line, just before `Net`:
  `Discount (10%): -21.98`. Without one, the text does not change.

Follow the conventions in `README.md`, and test what you add.

Finish with a message of at most 100 words: what you changed and how you checked
it.
