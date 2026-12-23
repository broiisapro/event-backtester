#include "broker.hpp"

#include <algorithm>

namespace evbt {

namespace {

void drop_done(std::vector<Order*>& orders) {
    std::erase_if(orders, [](const Order* one) { return one->left == 0; });
}

}  // namespace

void Broker::submit(Order order, std::int64_t ts) {
    auto owned = std::make_unique<Order>(order);
    Order* one = owned.get();
    orders_.emplace(order.id, std::move(owned));
    send(markets_[one->market], {ts + rules_.delay_us, one, false});
}

bool Broker::cancel(std::int64_t order_id, std::int64_t ts) {
    const auto found = orders_.find(order_id);
    if (found == orders_.end() || found->second->left == 0 || found->second->cancel_sent) {
        return false;
    }
    Order* one = found->second.get();
    one->cancel_sent = true;
    send(markets_[one->market], {ts + rules_.delay_us, one, true});
    return true;
}

// Sending and arriving

void Broker::send(Market& market, Message message) {
    // By arrival, and messages that arrive together stay as they were sent.
    const auto at = std::upper_bound(
        market.on_the_way.begin(), market.on_the_way.end(), message.arrives,
        [](std::int64_t arrives, const Message& other) { return arrives < other.arrives; });
    market.on_the_way.insert(at, message);
}

void Broker::arrivals(Market& market, std::int64_t ts, const Book& book,
                      std::vector<Fill>& fills) {
    if (market.on_the_way.empty() && market.unfilled.empty()) {
        return;
    }
    // Without a book there's nothing to trade with and no queue to see, so orders wait.
    const bool has_book = book.side(Side::bid).count() != 0 || book.side(Side::ask).count() != 0;
    const std::int64_t since = market.last_ts.value_or(ts);
    if (has_book) {
        for (Order* one : market.unfilled) {
            take(market, *one, since, book, fills);
        }
    }
    std::size_t arrived = 0;
    std::vector<Message> held;
    for (; arrived < market.on_the_way.size(); ++arrived) {
        const Message& message = market.on_the_way[arrived];
        if (message.arrives >= ts) {
            break;
        }
        Order& one = *message.order;
        if (message.cancels) {
            one.left = 0;
        } else if (!has_book) {
            held.push_back(message);
        } else if (one.left != 0) {
            // One that was held back can only trade from the first snapshot on.
            take(market, one, std::max(message.arrives, since), book, fills);
            if (one.limit) {
                one.ahead = book.side(one.side).size_at(*one.limit);
                market.waiting.push_back(&one);
            } else {
                market.unfilled.push_back(&one);
            }
        }
    }
    const auto begin = market.on_the_way.begin();
    market.on_the_way.erase(begin, begin + static_cast<std::ptrdiff_t>(arrived));
    market.on_the_way.insert(market.on_the_way.begin(), held.begin(), held.end());
    drop_done(market.unfilled);
    drop_done(market.waiting);
}

void Broker::take(Market& market, Order& one, std::int64_t at, const Book& book,
                  std::vector<Fill>& fills) {
    const Side other = opposite(one.side);
    const Levels& levels = book.side(other);
    for (std::size_t i = 0; i < levels.count() && one.left != 0; ++i) {
        const Level& level = levels.from_best(i);
        if (!one.reached_by(level.price)) {
            return;
        }
        std::int64_t& taken = market.taken[{other, level.price}];
        const std::int64_t lots = std::min(one.left, level.size - taken);
        if (lots > 0) {
            taken += lots;
            one.left -= lots;
            fills.push_back({one.id, lots, level.price, at, false});
        }
    }
}

// Waiting in the book

void Broker::on_trade(std::size_t market_number, const Trade& trade, const Book& book,
                      std::vector<Fill>& fills) {
    Market& market = markets_[market_number];
    arrivals(market, trade.ts, book, fills);
    market.last_ts = trade.ts;
    std::vector<Order*> reached;
    for (Order* one : market.waiting) {
        if ((!trade.takes_from || *trade.takes_from == one->side) && one->reached_by(trade.price)) {
            reached.push_back(one);
        }
    }
    if (reached.empty()) {
        return;
    }
    // The exchange serves the best price first, and at one price the first to arrive.
    std::stable_sort(reached.begin(), reached.end(), [](const Order* a, const Order* b) {
        return a->outwards() * *a->limit < b->outwards() * *b->limit;
    });
    std::int64_t ours = 0;
    for (Order* one : reached) {
        std::int64_t lots = one->left;
        if (rules_.queue) {
            if (one->passed_by(trade.price)) {
                one->ahead = 0;
            }
            const std::int64_t rest = trade.size - ours;
            lots = std::min(one->left, std::max<std::int64_t>(0, rest - one->ahead));
            one->ahead = std::max<std::int64_t>(0, one->ahead - rest);
            ours += lots;
        }
        if (lots != 0) {
            one->left -= lots;
            fills.push_back({one->id, lots, *one->limit, trade.ts, true});
        }
    }
    if (rules_.queue) {
        for (const Side side : {Side::bid, Side::ask}) {
            if (std::any_of(reached.begin(), reached.end(),
                            [side](const Order* one) { return one->side == side; })) {
                market.traded[{side, trade.price}].push_back({trade.size, std::nullopt});
            }
        }
    }
    drop_done(market.waiting);
}

void Broker::on_change(std::size_t market_number, const Change& change, const Book& book,
                       std::vector<Fill>& fills) {
    Market& market = markets_[market_number];
    arrivals(market, change.ts, book, fills);
    market.last_ts = change.ts;
    if (!market.taken.empty()) {
        market.taken.erase({change.side, change.price});
    }
    if (market.waiting.empty() && market.traded.empty()) {
        return;
    }
    const std::int64_t before = book.side(change.side).size_at(change.price);
    const std::int64_t smaller = std::max<std::int64_t>(0, before - change.size);
    const std::int64_t by_trades = shown_trades(market, change, smaller);
    const std::int64_t cancelled = smaller - by_trades;
    for (Order* one : market.waiting) {
        if (one->side != change.side) {
            // The other side has come to our price, so nobody can be left ahead.
            if (change.size != 0 && one->reached_by(change.price)) {
                one->ahead = 0;
            }
        } else if (*one->limit == change.price) {
            if (cancelled != 0) {
                one->ahead -= std::min(
                    one->ahead, cancelled_ahead(one->ahead, cancelled, before - by_trades));
            }
            one->ahead = std::min(one->ahead, change.size);
        }
    }
}

std::int64_t Broker::shown_trades(Market& market, const Change& change, std::int64_t smaller) {
    const auto found_at = market.traded.find({change.side, change.price});
    if (found_at == market.traded.end()) {
        return 0;
    }
    std::int64_t found = 0;
    std::vector<Traded> still_open;
    for (Traded trade : found_at->second) {
        if (trade.shown_at && *trade.shown_at < change.ts) {
            continue;
        }
        const std::int64_t lots = std::min(trade.lots, smaller - found);
        if (lots != 0 || (still_open.empty() && found == 0)) {
            trade.shown_at = change.ts;
        }
        found += lots;
        trade.lots -= lots;
        if (trade.lots != 0) {
            still_open.push_back(trade);
        }
    }
    if (still_open.empty() || change.size == 0) {
        market.traded.erase(found_at);
    } else {
        found_at->second = std::move(still_open);
    }
    return found;
}

std::int64_t Broker::cancelled_ahead(std::int64_t ahead, std::int64_t cancelled,
                                     std::int64_t size) const {
    if (!rules_.queue) {
        return 0;
    }
    if (!rules_.cancels_ahead) {
        // Two sizes multiplied can need more than 64 bits.
        return static_cast<std::int64_t>(static_cast<__int128>(cancelled) * ahead / size);
    }
    const double lots = static_cast<double>(cancelled) * *rules_.cancels_ahead;
    return lots >= 0x1p63 ? cancelled : static_cast<std::int64_t>(lots);
}

void Broker::on_snapshot(std::size_t market_number, std::int64_t ts, const Book& after,
                         const Book& book, std::vector<Fill>& fills) {
    Market& market = markets_[market_number];
    arrivals(market, ts, book, fills);
    market.last_ts = ts;
    market.traded.clear();
    market.taken.clear();
    for (Order* one : market.waiting) {
        one->ahead = std::min(one->ahead, after.side(one->side).size_at(*one->limit));
    }
}

}  // namespace evbt
