// The compiled part of evbt, imported in Python as evbt._core.
//
// Everything here reads the events of evbt/events.py and hands whole ticks and lots to the
// C++ book and broker. Prices, sizes in units and fees are worked out in Python, by the same
// lines for both cores.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <string>
#include <vector>

#include "book.hpp"
#include "broker.hpp"

namespace py = pybind11;

namespace {

// Names of attributes and values, made once. They live as long as the process.
struct Names {
    PyObject* ts = PyUnicode_InternFromString("ts");
    PyObject* symbol = PyUnicode_InternFromString("symbol");
    PyObject* side = PyUnicode_InternFromString("side");
    PyObject* taker_side = PyUnicode_InternFromString("taker_side");
    PyObject* price_ticks = PyUnicode_InternFromString("price_ticks");
    PyObject* size_lots = PyUnicode_InternFromString("size_lots");
    PyObject* bids = PyUnicode_InternFromString("bids");
    PyObject* asks = PyUnicode_InternFromString("asks");
    PyObject* bid = PyUnicode_InternFromString("bid");
    PyObject* buy = PyUnicode_InternFromString("buy");
    PyObject* trade_type = nullptr;
    PyObject* change_type = nullptr;
};

Names& names() {
    static Names one;
    return one;
}

py::object get(py::handle from, PyObject* name) {
    PyObject* value = PyObject_GetAttr(from.ptr(), name);
    if (value == nullptr) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(value);
}

std::int64_t to_int(py::handle value) {
    const long long number = PyLong_AsLongLong(value.ptr());
    if (number == -1 && PyErr_Occurred() != nullptr) {
        throw py::error_already_set();
    }
    return number;
}

std::int64_t get_int(py::handle from, PyObject* name) { return to_int(get(from, name)); }

bool same(py::handle one, py::handle other) { return one.is(other) || one.equal(other); }

bool is_a(py::handle event, PyObject* type) {
    if (reinterpret_cast<PyObject*>(Py_TYPE(event.ptr())) == type) {
        return true;
    }
    const int result = PyObject_IsInstance(event.ptr(), type);
    if (result < 0) {
        throw py::error_already_set();
    }
    return result != 0;
}

evbt::Side to_side(py::handle value) {
    return same(value, names().bid) ? evbt::Side::bid : evbt::Side::ask;
}

evbt::Book read_snapshot(py::handle event) {
    evbt::Book book;
    for (const auto side : {evbt::Side::bid, evbt::Side::ask}) {
        const py::object levels = get(event, side == evbt::Side::bid ? names().bids : names().asks);
        const auto rows = py::cast<std::vector<std::pair<std::int64_t, std::int64_t>>>(levels);
        // From the worst to the best, so that each goes to the end.
        for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
            book.add(side, row->first, row->second);
        }
    }
    return book;
}

class PyBook {
public:
    void apply(const py::object& event) {
        const bool is_change = is_a(event, names().change_type);
        const py::object symbol = get(event, names().symbol);
        if (symbol_.is_none()) {
            if (is_change) {
                return;
            }
        } else if (!same(symbol, symbol_)) {
            throw py::value_error("this is the book of " + std::string(py::repr(symbol_)) +
                                  ", not of " + std::string(py::repr(symbol)));
        }
        if (is_change) {
            book.change(to_side(get(event, names().side)), get_int(event, names().price_ticks),
                        get_int(event, names().size_lots));
            return;
        }
        evbt::Book next = read_snapshot(event);
        const auto& bids = next.side(evbt::Side::bid);
        const auto& asks = next.side(evbt::Side::ask);
        if (bids.count() != 0 && asks.count() != 0 &&
            bids.from_best(0).price >= asks.from_best(0).price) {
            throw py::value_error(std::string(py::str(symbol)) + ": the snapshot at " +
                                  std::to_string(get_int(event, names().ts)) +
                                  " is crossed, with a bid at " +
                                  std::to_string(bids.from_best(0).price) + " and an ask at " +
                                  std::to_string(asks.from_best(0).price));
        }
        next.dropped_levels = book.dropped_levels;
        book = std::move(next);
        symbol_ = symbol;
    }

    [[nodiscard]] py::object best(const py::object& side) const {
        const auto& levels = book.side(to_side(side));
        if (levels.count() == 0) {
            return py::none();
        }
        return py::make_tuple(levels.from_best(0).price, levels.from_best(0).size);
    }

    [[nodiscard]] py::list levels(const py::object& side, std::size_t n) const {
        const auto& levels = book.side(to_side(side));
        py::list result;
        for (std::size_t i = 0; i < std::min(n, levels.count()); ++i) {
            result.append(py::make_tuple(levels.from_best(i).price, levels.from_best(i).size));
        }
        return result;
    }

    [[nodiscard]] std::int64_t size_at(const py::object& side, std::int64_t price) const {
        return book.side(to_side(side)).size_at(price);
    }

    evbt::Book book;

private:
    py::object symbol_ = py::none();
};

class PyBroker {
public:
    PyBroker(std::vector<py::object> symbols, bool queue, std::optional<double> cancels_ahead,
             std::int64_t delay_us)
        : symbols_(std::move(symbols)), broker_(symbols_.size(), {queue, cancels_ahead, delay_us}) {}

    void submit(std::int64_t order_id, const py::object& symbol, const py::object& side,
                std::int64_t lots, std::optional<std::int64_t> limit, std::int64_t ts) {
        if (broker_.knows(order_id)) {
            throw py::value_error("order id " + std::to_string(order_id) + " was used before");
        }
        const auto book_side = same(side, names().buy) ? evbt::Side::bid : evbt::Side::ask;
        broker_.submit({order_id, market(symbol), book_side, lots, limit}, ts);
    }

    bool cancel(std::int64_t order_id, std::int64_t ts) { return broker_.cancel(order_id, ts); }

    // The fills as (order id, lots, price in ticks, time, whether the order was waiting).
    py::list on_event(const py::object& event, const PyBook& book) {
        fills_.clear();
        const std::size_t number = market(get(event, names().symbol));
        const std::int64_t ts = get_int(event, names().ts);
        if (is_a(event, names().change_type)) {
            broker_.on_change(number,
                              {ts, to_side(get(event, names().side)),
                               get_int(event, names().price_ticks),
                               get_int(event, names().size_lots)},
                              book.book, fills_);
        } else if (is_a(event, names().trade_type)) {
            const py::object taker = get(event, names().taker_side);
            std::optional<evbt::Side> takes_from;
            if (!taker.is_none()) {
                takes_from = same(taker, names().buy) ? evbt::Side::ask : evbt::Side::bid;
            }
            broker_.on_trade(number,
                             {ts, takes_from, get_int(event, names().price_ticks),
                              get_int(event, names().size_lots)},
                             book.book, fills_);
        } else {
            broker_.on_snapshot(number, ts, read_snapshot(event), book.book, fills_);
        }
        py::list result;
        for (const auto& fill : fills_) {
            result.append(
                py::make_tuple(fill.order_id, fill.lots, fill.price, fill.exec_ts, fill.maker));
        }
        return result;
    }

private:
    [[nodiscard]] std::size_t market(const py::object& symbol) const {
        for (std::size_t i = 0; i < symbols_.size(); ++i) {
            if (symbols_[i].is(symbol)) {
                return i;
            }
        }
        for (std::size_t i = 0; i < symbols_.size(); ++i) {
            if (symbols_[i].equal(symbol)) {
                return i;
            }
        }
        PyErr_SetObject(PyExc_KeyError, symbol.ptr());
        throw py::error_already_set();
    }

    std::vector<py::object> symbols_;
    evbt::Broker broker_;
    std::vector<evbt::Fill> fills_;
};

}  // namespace

PYBIND11_MODULE(_core, module) {
    module.doc() = "The compiled part of evbt.";
    module.def(
        "cplusplus", [] { return __cplusplus; },
        "The C++ standard this was built with, for example 202002.");

    const py::module_ events = py::module_::import("evbt.events");
    names().trade_type = py::object(events.attr("TradePrint")).release().ptr();
    names().change_type = py::object(events.attr("BookChange")).release().ptr();

    py::class_<PyBook>(module, "Book", "L2Book from evbt/book/l2.py, in C++.")
        .def(py::init<>())
        .def("apply", &PyBook::apply, py::arg("event"))
        .def("best", &PyBook::best, py::arg("side"))
        .def("levels", &PyBook::levels, py::arg("side"), py::arg("n"))
        .def("size_at", &PyBook::size_at, py::arg("side"), py::arg("price_ticks"))
        .def_property_readonly("dropped_levels",
                               [](const PyBook& one) { return one.book.dropped_levels; });

    py::class_<PyBroker>(module, "Broker", "The rules of BookBroker, in whole ticks and lots.")
        .def(py::init<std::vector<py::object>, bool, std::optional<double>, std::int64_t>(),
             py::arg("symbols"), py::arg("queue"), py::arg("cancels_ahead"), py::arg("delay_us"))
        .def("submit", &PyBroker::submit, py::arg("order_id"), py::arg("symbol"), py::arg("side"),
             py::arg("lots"), py::arg("limit"), py::arg("ts"))
        .def("cancel", &PyBroker::cancel, py::arg("order_id"), py::arg("ts"))
        .def("on_event", &PyBroker::on_event, py::arg("event"), py::arg("book"));
}
