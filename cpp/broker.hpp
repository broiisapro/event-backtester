// Fills orders from an order book, in whole ticks and lots.
//
// The same rules as BookBroker in evbt/execution/l2_broker.py, which explains them. The two
// are kept in the same order, function by function, and a test compares their fills.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "book.hpp"

namespace evbt {

struct Rules {
    bool queue;  // False: the first trade at the limit fills the whole order.
    std::optional<double> cancels_ahead;  // Without a value: in proportion.
    std::int64_t delay_us;
};

struct Fill {
    std::int64_t order_id;
    std::int64_t lots;
    std::int64_t price;
    std::int64_t exec_ts;
    bool maker;
};

struct Trade {
    std::int64_t ts;
    std::optional<Side> takes_from;  // The side of the orders that waited, if it's known.
    std::int64_t price;
    std::int64_t size;
};

struct Change {
    std::int64_t ts;
    Side side;
    std::int64_t price;
    std::int64_t size;
};

struct Order {
    std::int64_t id;
    std::size_t market;
    Side side;
    std::int64_t left;
    std::optional<std::int64_t> limit;
    std::int64_t ahead = 0;
    bool cancel_sent = false;

    [[nodiscard]] std::int64_t outwards() const { return side == Side::bid ? -1 : 1; }
    [[nodiscard]] bool reached_by(std::int64_t price) const {
        return !limit || (price - *limit) * outwards() >= 0;
    }
    [[nodiscard]] bool passed_by(std::int64_t price) const {
        return limit && (price - *limit) * outwards() > 0;
    }
};

class Broker {
public:
    Broker(std::size_t markets, Rules rules) : rules_(rules), markets_(markets) {}

    [[nodiscard]] bool knows(std::int64_t order_id) const { return orders_.contains(order_id); }
    void submit(Order order, std::int64_t ts);
    bool cancel(std::int64_t order_id, std::int64_t ts);

    // One for each kind of event. `book` is as it was before the event.
    void on_trade(std::size_t market, const Trade& trade, const Book& book, std::vector<Fill>& fills);
    void on_change(std::size_t market, const Change& change, const Book& book,
                   std::vector<Fill>& fills);
    // `after` is the book that the snapshot describes.
    void on_snapshot(std::size_t market, std::int64_t ts, const Book& after, const Book& book,
                     std::vector<Fill>& fills);

private:
    using At = std::pair<Side, std::int64_t>;

    struct Message {
        std::int64_t arrives;
        Order* order;
        bool cancels;
    };

    struct Traded {
        std::int64_t lots;
        std::optional<std::int64_t> shown_at;
    };

    struct Market {
        std::optional<std::int64_t> last_ts;
        std::vector<Message> on_the_way;
        std::vector<Order*> unfilled;
        std::vector<Order*> waiting;
        std::map<At, std::vector<Traded>> traded;
        std::map<At, std::int64_t> taken;
    };

    static void send(Market& market, Message message);
    static void arrivals(Market& market, std::int64_t ts, const Book& book,
                         std::vector<Fill>& fills);
    static void take(Market& market, Order& one, std::int64_t at, const Book& book,
                     std::vector<Fill>& fills);
    static std::int64_t shown_trades(Market& market, const Change& change, std::int64_t smaller);
    [[nodiscard]] std::int64_t cancelled_ahead(std::int64_t ahead, std::int64_t cancelled,
                                               std::int64_t size) const;

    Rules rules_;
    std::vector<Market> markets_;
    std::unordered_map<std::int64_t, std::unique_ptr<Order>> orders_;
};

}  // namespace evbt
