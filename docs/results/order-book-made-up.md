# How orders fill, on a made-up order book

**These numbers say nothing about a real market.** The order book is made up from a seed. They show what the way orders fill does to one strategy when everything else stays the same.

|  | Nobody ahead | Queue, 0% of cancellations ahead | Queue, cancellations in proportion | Queue, 100% of cancellations ahead |
| --- | --- | --- | --- | --- |
| Orders sent | 576 | 866 | 867 | 860 |
| Orders filled at least in part | 412 | 333 | 340 | 338 |
| Share filled, of the units sent | 71.6% | 36.0% | 36.5% | 36.8% |
| Traded, USD | 211,474.71 | 150,993.66 | 153,048.42 | 153,491.65 |
| Gain, USD | 0.45 | -0.01 | 0.00 | 0.01 |
| Better than the middle when filled, bps | 0.028 | 0.010 | 0.011 | 0.011 |
| Price move after 1 s, bps | -0.002 | -0.004 | -0.004 | -0.004 |
| Price move after 10 s, bps | -0.002 | -0.010 | -0.010 | -0.010 |
| Price move after 60 s, bps | -0.004 | -0.012 | -0.012 | -0.012 |

What each row means is on the [page on evaluation](../evaluation.md#does-waiting-in-the-queue-matter).

- **Filling as if nobody were ahead doubles the share filled**: 72 % of what was sent, against 36 to 37 % when orders wait in a queue.
- **The fills it adds are the good ones.** With a queue, the price moves further against the trade afterwards, and the fills start closer to the middle.
- **What cancellations do to the queue hardly matters here.** The three queue columns are close together. On a real order book they need not be.
- **The gain is tiny, and it depends on the fills.** At best it is 45 cents on 211,000 dollars traded, before any fees. Once orders queue, even that is gone.

The strategy leans towards the side of the book with more waiting. The hour has 3,600 seconds, and orders take 50 milliseconds to arrive.

## Why there is no real hour

None of the exchanges whose terms were read by 22 December 2026 clearly allows publishing results worked out from its order books. The code reads recorded order books, so anyone can do the comparison on their own files, within the terms that hold for them.

## Do it again

The first and third columns are `configs/obi_naive.yaml` and `configs/obi_queue.yaml`. For the other two, copy the second file and set `cancels_ahead` to 0 and to 1. Then:

```sh
uv run evbt run configs/obi_naive.yaml --out runs/naive
uv run evbt run configs/obi_queue.yaml --out runs/queue
uv run evbt compare runs/naive runs/queue
```

A test does all four and fails if this table is no longer what comes out.
