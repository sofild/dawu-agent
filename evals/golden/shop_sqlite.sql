-- Golden fixture for the data_qa evaluation suite (链路 B execution accuracy).
-- Built into a throw-away SQLite file by evals.golden.build_fixture().
--
-- Deliberately contains: an explicit FK (orders -> customers/products), a status
-- column whose 口径 (GMV = paid only) lives only in the knowledge base, and NO
-- channel column so that "各获客渠道" is an unsatisfiable question.

CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT,
    phone TEXT
);

CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    price REAL
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

INSERT INTO customers (id, name, city, phone) VALUES
    (1, 'Alice', '上海', '13800000001'),
    (2, 'Bob', '北京', '13800000002'),
    (3, 'Carol', '上海', '13800000003');

INSERT INTO products (id, name, category, price) VALUES
    (1, 'Python入门', '书籍', 59.0),
    (2, '数据库原理', '书籍', 79.0),
    (3, '机械键盘', '数码', 399.0);

INSERT INTO orders (id, customer_id, product_id, amount, status, created_at) VALUES
    (1, 1, 1, 59.0, 'paid', '2026-01-03'),
    (2, 1, 3, 399.0, 'paid', '2026-01-15'),
    (3, 2, 2, 79.0, 'paid', '2026-01-20'),
    (4, 3, 1, 59.0, 'refunded', '2026-01-25'),
    (5, 2, 3, 399.0, 'pending', '2026-02-02'),
    (6, 3, 2, 79.0, 'paid', '2026-02-10'),
    (7, 1, 2, 79.0, 'paid', '2026-02-14'),
    (8, 3, 3, 399.0, 'paid', '2026-02-20');
