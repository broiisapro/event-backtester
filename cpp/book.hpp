// One order book in whole ticks and lots. The same rules as L2Book in evbt/book/l2.py.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace evbt {

enum class Side : std::uint8_t { bid, ask };

constexpr Side opposite(Side side) { return side == Side::bid ? Side::ask : Side::bid; }

struct Level {
    std::int64_t price;
    std::int64_t size;
};

// The levels of one side, sorted so that the best comes last: most changes are near the
// best price, and the end of a vector is where adding and removing is cheap.
class Levels {
public:
    explicit Levels(Side side) : sign_(side == Side::bid ? 1 : -1) {}

    void clear() { levels_.clear(); }

    void set(std::int64_t price, std::int64_t size) {
        const auto at = find(price);
        const bool found = at != levels_.end() && at->price == price;
        if (size != 0) {
            if (found) {
                at->size = size;
            } else {
                levels_.insert(at, Level{price, size});
            }
        } else if (found) {
            levels_.erase(at);
        }
    }

    // Removes every level at `price` or better, and returns how many there were.
    std::int64_t drop_through(std::int64_t price) {
        std::int64_t dropped = 0;
        while (!levels_.empty() && sign_ * levels_.back().price >= sign_ * price) {
            levels_.pop_back();
            ++dropped;
        }
        return dropped;
    }

    [[nodiscard]] std::int64_t size_at(std::int64_t price) const {
        const auto at = const_cast<Levels*>(this)->find(price);
        return at != levels_.end() && at->price == price ? at->size : 0;
    }

    [[nodiscard]] std::size_t count() const { return levels_.size(); }

    // The best level is number 0. `i` must be below count().
    [[nodiscard]] const Level& from_best(std::size_t i) const {
        return levels_[levels_.size() - 1 - i];
    }

private:
    std::vector<Level>::iterator find(std::int64_t price) {
        return std::lower_bound(
            levels_.begin(), levels_.end(), price,
            [this](const Level& one, std::int64_t p) { return sign_ * one.price < sign_ * p; });
    }

    std::int64_t sign_;
    std::vector<Level> levels_;
};

class Book {
public:
    [[nodiscard]] const Levels& side(Side side) const { return side == Side::bid ? bids_ : asks_; }

    void clear() {
        bids_.clear();
        asks_.clear();
    }

    // A level of a snapshot, which has nothing to cross.
    void add(Side side, std::int64_t price, std::int64_t size) { levels(side).set(price, size); }

    // The change stands, and the levels it crosses on the other side are dropped.
    void change(Side side, std::int64_t price, std::int64_t size) {
        levels(side).set(price, size);
        if (size != 0) {
            dropped_levels += levels(opposite(side)).drop_through(price);
        }
    }

    std::int64_t dropped_levels = 0;

private:
    Levels& levels(Side side) { return side == Side::bid ? bids_ : asks_; }

    Levels bids_{Side::bid};
    Levels asks_{Side::ask};
};

}  // namespace evbt
