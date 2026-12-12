# EntropyMesh

*Exploring information dynamics in embedded sensor networks.*

EntropyMesh is a work-in-progress experimental platform, written in Rust, for investigating how the information structure of physical processes can be exploited for prediction and communication in resource-constrained sensor networks.

The longer-term aim is a small network of nodes that learn from their own measurements, make local decisions about what to communicate, and benefit from information available elsewhere in the network.

The current implementation consists of two ESP32-C6 nodes: one samples a temperature/humidity sensor, performing live sensing, adaptive prediction and on-device evaluation of reporting policies, and reports measurements over an IEEE 802.15.4 radio link; the other receives them and reconstructs the stream live.

## Motivation

Not every new measurement provides entirely new information. Physical processes often exhibit temporal correlations that make their future, to some extent, predictable from their past. An information-theoretic measure of this is the finite-history *active information storage*,

$$
\mathrm{AIS}_k(X) = I\!\left(X_{t+1}; X_t^{(k)}\right)
= H(X_{t+1}) - H\!\left(X_{t+1} \mid X_t^{(k)}\right),
$$

where $X_t^{(k)}$ denotes the last $k$ observations.

With synchronized prediction models at a sender and receiver, a sensor node can report a measurement only when its prediction error exceeds a tolerance $\varepsilon$. Under ideal communication, this bounds the reconstruction error of the quantized signal while potentially reducing the number of reports - an event-triggered counterpart to the classical rate-distortion problem.

How much of the predictive structure of a physical process can be exploited by a resource-constrained device? How do its information-theoretic properties relate to the effectiveness of different prediction and reporting strategies?

With multiple nodes, a further quantity of interest is the *transfer entropy*,

$$
T_{Y\rightarrow X}^{(\ell,k)}
= I\!\left(X_{t+1}; Y_t^{(\ell)} \mid X_t^{(k)}\right),
$$

which characterizes the additional predictive information available in another node's measurement history, beyond that available in one's own.

Could such relationships inform distributed prediction and communication? Does the informational topology that emerges, of who informs whom, differ from the physical communication topology?

## Current implementation

- [`core/`](core/) — `entropymesh-core`, a hardware-independent `no_std` library providing discrete entropy, conditional entropy, mutual information and transfer entropy estimators, quantized observations, a causal normalized least-mean-squares (NLMS) predictor, and three reporting policies: periodic, send-on-delta and predictive. It also defines the wire protocol and receiver-side reconstruction for the node-to-node radio link. Covered by host-side tests.
- Firmware (repository root) — samples an SHT40 temperature/humidity sensor at approximately 1 Hz on an ESP32-C6, quantizes the temperature measurements to a 0.05 °C grid, evaluates all three reporting policies live, and produces a CSV trace of prediction diagnostics and reporting decisions. With the `radio` feature enabled, the same tree also builds two radio images: a sender that emits the reporting policy's transmissions and periodic heartbeat keyframes as IEEE 802.15.4 frames, and a receiver that decodes them and reconstructs the stream live.
- [`core/examples/`](core/examples/) — reproducible experiments exploring finite-history information storage, transfer entropy between delayed signals, causal prediction alone and with an aligned neighbour series, reporting policies, and the trade-off between reporting frequency and reconstruction accuracy.

## Try it

### Host side

No hardware required:

```sh
make test        # library tests
make ais         # finite-history information storage
make transfer    # transfer entropy between delayed signals
make predictor   # causal prediction baseline
make cooperative # causal prediction with an aligned neighbour series
make reporting   # reporting-policy comparison
make distortion  # tolerance / traffic / distortion sweep
```

### Hardware side

The current setup uses an ESP32-C6-DevKitC-1 and an SHT40 sensor connected over I²C.

| SHT40 | ESP32-C6 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SDA | GPIO6 |
| SCL | GPIO7 |

```sh
make build                                # build the firmware
make flash                                # flash it; serial output streams to the terminal
make capture                              # record a trace to output/trace.csv (Ctrl+C to stop)
make replay TRACE=output/trace.csv        # replay a capture through the same pipeline
```

For the replay comparison, the capture must cover a device boot: run `make capture` first, it waits for output, then press the board's reset button (or replug the USB cable); the replay starts from the boot header that follows, so a few rows recorded before the reset are harmless. Let it record for a few minutes and stop it with Ctrl+C. The replay re-derives the prediction diagnostics and reporting decisions on the host from the raw temperature column alone. On captures taken this way, the host and embedded implementations have agreed on all printed diagnostic columns.

Two boards form the radio link: `make flash-sender` flashes the sender onto `PORT` (default `/dev/ttyACM0`), `make flash-receiver` the receiver onto `RECEIVER_PORT` (default `/dev/ttyACM1`). The receiver prints one line per received frame - acceptance decision, reconstruction and its twin's prediction - plus a periodic status row.

## Limitations and further directions

- Two nodes, one sensor, minutes-long traces. The nodes exchange measurements over an IEEE 802.15.4 link on the bench, and the receiver's predictive twin has tracked the sender's exactly over the exchange windows; deliberate loss, longer synchronized traces and multi-node operation are not yet exercised.
- Information-theoretic estimates use discrete plug-in estimators and depend on the quantization, history length and available sample size.
- Information-theoretic analysis is currently performed on the host. Embedded reporting decisions are driven by prediction errors and fixed thresholds.
- The predictor is a deliberately small NLMS filter.
- Measuring information transfer between live nodes, and multi-node analysis, are future work.

Coming up next: loss behaviour on the live link and longer synchronized measurements. Beyond these, a direction of interest is whether estimates of information storage and transfer can inform the nodes' prediction and reporting strategies, allowing the network to adapt its communication behaviour to the changing informational relationships between the physical processes it observes.

## References

- M. Prokopenko, F. Boschetti, and A. J. Ryan, "An Information-Theoretic Primer on Complexity, Self-Organization, and Emergence", *Complexity* **15**, 11–28 (2009). https://doi.org/10.1002/cplx.20249
- J. T. Lizier, M. Prokopenko, and A. Y. Zomaya, "Local Measures of Information Storage in Complex Distributed Computation", *Information Sciences* **208**, 39–54 (2012). https://doi.org/10.1016/j.ins.2012.04.016
- T. Schreiber, "Measuring Information Transfer", *Physical Review Letters* **85**, 461–464 (2000). https://doi.org/10.1103/PhysRevLett.85.461

---

Built with Rust (stable toolchain, pinned in [`rust-toolchain.toml`](rust-toolchain.toml)) and [esp-hal](https://github.com/esp-rs/esp-hal). The [`Makefile`](Makefile) wraps the embedded-target and experimental workflows.
