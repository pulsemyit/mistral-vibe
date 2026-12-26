CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_ref TEXT NOT NULL,
    cents INTEGER NOT NULL
);

CREATE TABLE invoices (
    id INTEGER PRIMARY KEY,
    customer_ref TEXT NOT NULL,
    order_id INTEGER NOT NULL REFERENCES orders (id)
);
