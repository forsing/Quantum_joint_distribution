# Quantum_joint_distribution



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
V1 — KVANTNA USLOVNA ZAJEDNIČKA RASPODELA

Ideja:
    Uči se raspodela cele kombinacije uslovljena istorijom.
    Ne nameće se normalna raspodela.
    Kovarijansa sama nije dovoljna da odredi zajedničku raspodelu.

Kvantni deo:
    Pet kubita, 32 kompleksne amplitude.
    Istorijski ulaz određuje početne amplitude i parametre kola.
    Qiskit izvršava lokalnu Statevector simulaciju.
    Preklapanje kvantnih stanja neposredno određuje predikciju.

Klasični deo:
    Priprema istorijskih karakteristika.
    Standardizacija samo na trening ulazima.
    Normalizacija kvantnih težina.
    Hronološki izbor parametara.
    Sabiranje mase istih celih kombinacija.
    Tačan izbor maksimuma na dozvoljenoj podršci.

Matematička konstrukcija:
    psi(x) = U(x) a(x)

    K(x, x_i) = |<psi(x_i), psi(x)>|^2

    w_i(x) = exp(beta * K(x, x_i))
             / sum_j exp(beta * K(x, x_j))

    P(Y = c | x) = sum_{i: Y_i = c} w_i(x)

    Ovo je lokalna regresija empirijske raspodele.
    Nema klasifikatora, Ridge sloja, matrice W ni projekcije 7 x 39.

Ograničenje:
    Podrška raspodele sadrži samo trening kombinacije.
    Nepoznata kombinacija ima verovatnoću nula.
    V1 zato ne može predložiti novu, ranije neviđenu kombinaciju.

Hronologija:
    Prvih 70% prelaza: početni trening.
    Sledećih 15%: validacija i izbor parametara.
    Poslednjih 15%: odvojeni test.

    Za test se model ponovo uči na prvih 85% prelaza.
    Tokom svakog evaluacionog bloka model ostaje fiksan.
    Ulaz svakog kola koristi samo tada poznata prethodna kola.

    Završni model koristi svih N - 1 istorijskih prelaza.

Izbor kombinacije:
    Ne zaokružuje sedam proseka.
    Ne dopunjava brojeve.
    Ne generiše slučajne kombinacije.
    Ne menja rezultat da bi se CSV rezultati razlikovali.
    Bira maksimum mase cele kombinacije.
    Primenjuje izričito zadato ograničenje:
    najviše četiri uzastopna broja.

Provere:
    Ugrađene provere nisu tvrdnja da je ovaj fajl ranije izvršen.

Okruženje:
    Python 3.11
    NumPy
    Qiskit 1.4.4
    Lokalni simulator, bez IBM naloga i bez kvantnog hardvera.
"""

import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_2988.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_plus_1744.csv"),
)



DETAILS = False

N_QUBITS = 5
STATE_SIZE = 2 ** N_QUBITS
N_FEATURES = 31

# Ovo su dužine ulaznih sažetaka.
# One ne ograničavaju broj istorijskih trening prelaza.
HISTORY_SCALES = (1, 2, 4, 8)

# Parametri se biraju isključivo na validaciji.
ANGLE_SCALES = (0.5, 1.0, 2.0)
BETAS = (2.0, 8.0, 32.0)

TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85

MIN_DRAWS = 100
BATCH_SIZE = 64
MAX_CONSECUTIVE = 4


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_draws(path):
    """CSV bez zaglavlja: tačno sedam celih brojeva po redu."""
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)

            require(
                len(fields) == 7,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )
            require(
                all(re.fullmatch(r"[+-]?\d+", item) for item in fields),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            values = tuple(int(item) for item in fields)

            require(
                all(1 <= number <= 39 for number in values),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )
            require(
                len(set(values)) == 7,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            # Sortiranje brojeva unutar kola ne menja hronologiju kola.
            rows.append(sorted(values))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def history_features(draws):
    """
    Za granicu t koristi isključivo draws[:t].

    Prvih 28 karakteristika:
        Sedam pozicionih sredina za svaku od četiri skale.

    Poslednje tri karakteristike:
        Prosečni proizvodi susednih sortiranih pozicija,
        za skale 1, 4 i 8.

    Proizvodi uvode informacije o zajedničkom pojavljivanju.
    To nisu istorijske učestalosti pojedinačnih brojeva.
    """
    normalized = (draws.astype(np.float64) - 20.0) / 19.0
    n = len(draws)

    prefix = np.vstack(
        (
            np.zeros((1, 7), dtype=np.float64),
            np.cumsum(normalized, axis=0),
        )
    )

    adjacent_products = np.mean(
        normalized[:, :-1] * normalized[:, 1:],
        axis=1,
    )
    product_prefix = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(adjacent_products),
        )
    )

    features = np.empty((n, N_FEATURES), dtype=np.float64)

    for t in range(1, n + 1):
        position = 0

        for width in HISTORY_SCALES:
            start = max(0, t - width)
            count = t - start

            features[t - 1, position:position + 7] = (
                prefix[t] - prefix[start]
            ) / count

            position += 7

        for width in (1, 4, 8):
            start = max(0, t - width)
            count = t - start

            features[t - 1, position] = (
                product_prefix[t] - product_prefix[start]
            ) / count

            position += 1

    require(
        np.isfinite(features).all(),
        "Istorijske karakteristike nisu konačne.",
    )

    # Ulaz istorije do kola t predviđa kolo t + 1.
    # Poslednji ulaz predviđa nepoznato NEXT kolo.
    return features[:-1], draws[1:].copy(), features[-1]


@dataclass
class Scaler:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, features):
        center = np.mean(features, axis=0)
        scale = np.std(features, axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return cls(center=center, scale=scale)

    def transform(self, features):
        standardized = (features - self.center) / self.scale

        # Ograničen opseg za stabilno kodiranje.
        # Standardizacija ne pretpostavlja normalnu raspodelu.
        return (2.0 / np.pi) * np.arctan(standardized)


def quantum_parts(encoded, angle_scale):
    """
    Priprema amplituda i kolo zavisno od ulaza.

    Konstantna prva amplituda čuva informaciju o veličini
    preostalih komponenti posle normalizacije.

    Kolo nije zajednička, konstantna rotacija svih ulaza.
    Njegovi uglovi zavise od konkretnog istorijskog ulaza.
    """
    encoded = np.asarray(encoded, dtype=np.float64)

    require(
        encoded.shape == (N_FEATURES,),
        "Neispravan oblik kvantnog ulaza.",
    )

    amplitudes = np.concatenate(
        (np.ones(1, dtype=np.float64), encoded)
    )
    amplitudes /= np.linalg.norm(amplitudes)

    circuit = QuantumCircuit(N_QUBITS)

    for layer in range(2):
        offset = 15 * layer

        for qubit in range(N_QUBITS):
            rz_angle = (
                np.pi
                * angle_scale
                * encoded[(offset + qubit) % N_FEATURES]
            )
            ry_angle = (
                np.pi
                * angle_scale
                * encoded[(offset + 5 + qubit) % N_FEATURES]
            )

            circuit.rz(float(rz_angle), qubit)
            circuit.ry(float(ry_angle), qubit)

        for qubit in range(N_QUBITS):
            neighbour = (qubit + 1) % N_QUBITS

            coupling = (
                np.pi
                * angle_scale
                * encoded[(offset + 10 + qubit) % N_FEATURES]
            )

            circuit.rzz(float(coupling), qubit, neighbour)

    return amplitudes, circuit


def quantum_state(encoded, angle_scale):
    """
    Kvantni deo glavnog prediktivnog toka.

    Statevector(amplitudes) direktno postavlja amplitudno stanje
    lokalnog simulatora. Qiskit zatim izvršava parametrizovano kolo.

    Nema merenja sa slučajnim uzorcima i nema shot šuma.
    """
    amplitudes, circuit = quantum_parts(encoded, angle_scale)

    state = Statevector(amplitudes).evolve(circuit)
    data = np.asarray(state.data, dtype=np.complex128)

    require(
        np.isfinite(data).all(),
        "Kvantno stanje sadrži neispravne amplitude.",
    )
    require(
        np.isclose(np.vdot(data, data).real, 1.0, atol=1e-9),
        "Kvantno stanje nije normalizovano.",
    )

    return data


def quantum_states(encoded_rows, angle_scale):
    return np.vstack(
        [quantum_state(row, angle_scale) for row in encoded_rows]
    )


def longest_run(combination):
    longest = 1
    current = 1

    for left, right in zip(combination[:-1], combination[1:]):
        current = current + 1 if right == left + 1 else 1
        longest = max(longest, current)

    return longest


def distribution_from_kernel(kernel_row, inverse, count, beta):
    """
    Stabilna normalizacija težina, pa sabiranje istih kombinacija.

    Ne dodaje uniformnu raspodelu preko svih Loto kombinacija.
    Svaka masa potiče iz postojećeg istorijskog prelaza.
    """
    kernel_row = np.asarray(kernel_row, dtype=np.float64)

    require(
        np.isfinite(kernel_row).all(),
        "Kvantno jezgro sadrži neispravne vrednosti.",
    )
    require(
        np.min(kernel_row) >= -1e-9
        and np.max(kernel_row) <= 1.0 + 1e-9,
        "Kvantna vernost je van opsega [0, 1].",
    )

    kernel_row = np.clip(kernel_row, 0.0, 1.0)
    logits = beta * (kernel_row - np.max(kernel_row))
    weights = np.exp(logits)
    weights /= np.sum(weights)

    probability = np.bincount(
        inverse,
        weights=weights,
        minlength=count,
    ).astype(np.float64)

    require(
        np.all(probability >= 0.0),
        "Negativna masa zajedničke raspodele.",
    )
    require(
        np.isclose(np.sum(probability), 1.0, atol=1e-10),
        "Zajednička raspodela nije normalizovana.",
    )

    return probability


class QuantumJointModel:
    def __init__(self, features, targets, angle_scale):
        self.angle_scale = float(angle_scale)
        self.scaler = Scaler.fit(features)

        encoded = self.scaler.transform(features)
        self.states = quantum_states(encoded, self.angle_scale)

        self.combinations, self.inverse = np.unique(
            targets,
            axis=0,
            return_inverse=True,
        )

        self.lookup = {
            tuple(int(value) for value in row): index
            for index, row in enumerate(self.combinations)
        }

        self.allowed = np.asarray(
            [
                longest_run(row) <= MAX_CONSECUTIVE
                for row in self.combinations
            ],
            dtype=bool,
        )

        require(
            np.any(self.allowed),
            "Trening nema kombinaciju sa najviše četiri uzastopna broja.",
        )

        self.training_count = len(features)

    def kernel(self, features):
        features = np.atleast_2d(features)
        encoded = self.scaler.transform(features)
        query_states = quantum_states(encoded, self.angle_scale)

        # Klasično sabiranje izlaznih kvantnih amplituda.
        # Ovo računa Bornovu verovatnoću preklapanja stanja.
        #
        # Ekvivalentno je verovatnoći ishoda |00000>
        # pri izvršenju U_trening^dagger U_upit, uključujući
        # pripremu početnih amplituda oba ulaza.
        #
        # Ne zamenjuje kvantna stanja klasičnim regresorom.
        overlap = query_states @ self.states.conj().T
        fidelity = np.abs(overlap) ** 2

        require(
            np.isfinite(fidelity).all(),
            "Neispravno kvantno jezgro.",
        )
        require(
            np.max(fidelity) <= 1.0 + 1e-8,
            "Kvantna vernost prelazi jedan.",
        )

        return np.clip(fidelity, 0.0, 1.0)

    def distribution(self, kernel_row, beta):
        return distribution_from_kernel(
            kernel_row,
            self.inverse,
            len(self.combinations),
            beta,
        )

    def decode(self, probability):
        """
        Tačan maksimum na dozvoljenoj trening podršci.

        Ograničenje uzastopnih brojeva menja skup dozvoljenih
        odluka. Ne prepisuje niti prikriva naučenu raspodelu.

        np.unique leksikografski sortira podršku.
        Potpuno jednake mase zato imaju determinističan izbor.
        """
        scores = np.where(self.allowed, probability, -np.inf)
        selected = int(np.argmax(scores))
        combination = self.combinations[selected].copy()

        require(
            np.isclose(
                probability[selected],
                np.max(probability[self.allowed]),
                atol=1e-12,
            ),
            "Dekoder nije izabrao maksimum.",
        )
        require(
            len(np.unique(combination)) == 7,
            "NEXT sadrži duplikate.",
        )
        require(
            np.all((combination >= 1) & (combination <= 39)),
            "NEXT sadrži broj van opsega.",
        )
        require(
            longest_run(combination) <= MAX_CONSECUTIVE,
            "NEXT krši ograničenje uzastopnih brojeva.",
        )

        return combination


@dataclass
class Metrics:
    count: int = 0
    hits_sum: int = 0
    exact_sum: int = 0
    brier_sum: float = 0.0
    unsupported_sum: int = 0

    def add(self, prediction, target, probability, lookup):
        target_key = tuple(int(value) for value in target)
        target_index = lookup.get(target_key)

        target_probability = (
            0.0
            if target_index is None
            else float(probability[target_index])
        )

        # Brier cele diskretne raspodele:
        # sum_c (P(c) - 1[c = cilj])^2
        #
        # Formula ostaje tačna kada cilj nije u podršci.
        brier = (
            1.0
            + float(np.dot(probability, probability))
            - 2.0 * target_probability
        )

        require(
            -1e-10 <= brier <= 2.0 + 1e-10,
            "Brier rezultat je van očekivanog opsega.",
        )

        hits = len(set(map(int, prediction)) & set(map(int, target)))

        self.count += 1
        self.hits_sum += hits
        self.exact_sum += int(np.array_equal(prediction, target))
        self.brier_sum += brier
        self.unsupported_sum += int(target_index is None)

    @property
    def mean_hits(self):
        return self.hits_sum / self.count

    @property
    def mean_brier(self):
        return self.brier_sum / self.count

    def selection_key(self):
        # Primarni cilj: prosečan broj pogodaka NEXT odluke.
        # Kod jednakog rezultata: manji Brier cele raspodele.
        return self.mean_hits, -self.mean_brier


def evaluate(model, features, targets, betas):
    results = {float(beta): Metrics() for beta in betas}

    for start in range(0, len(features), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(features))
        kernel_block = model.kernel(features[start:stop])

        for local_index, kernel_row in enumerate(kernel_block):
            target = targets[start + local_index]

            for beta in betas:
                probability = model.distribution(kernel_row, beta)
                prediction = model.decode(probability)

                results[float(beta)].add(
                    prediction,
                    target,
                    probability,
                    model.lookup,
                )

    return results


def print_metrics(label, metrics):
    print(
        f"{label}: pogodaka {metrics.mean_hits:.3f}/7"
        f" | Brier {metrics.mean_brier:.6f}"
        f" | 7/7 {metrics.exact_sum}/{metrics.count}"
    )

    if DETAILS:
        print(
            f"{label}: ciljeva van trening podrške "
            f"{metrics.unsupported_sum}/{metrics.count}"
        )


def full_preparation(encoded, angle_scale):
    """Potpuno kolo za proveru veze amplituda i preklapanja."""
    amplitudes, evolution = quantum_parts(encoded, angle_scale)

    circuit = QuantumCircuit(N_QUBITS)
    circuit.append(StatePreparation(amplitudes), range(N_QUBITS))
    circuit.compose(evolution, inplace=True)

    return circuit


def internal_checks():
    """
    Determinističke provere bez CSV rezultata i bez slučajnih uzoraka.

    Ove provere se izvršavaju tek pri korisnikovom pokretanju fajla.
    """
    first = np.linspace(-0.8, 0.7, N_FEATURES)
    second = np.cos(np.arange(N_FEATURES, dtype=float)) * 0.6

    first_state = quantum_state(first, 1.0)
    second_state = quantum_state(second, 1.0)

    require(
        np.isclose(
            abs(np.vdot(first_state, first_state)) ** 2,
            1.0,
            atol=1e-9,
        ),
        "Provera K(x, x) nije prošla.",
    )

    first_circuit = full_preparation(first, 1.0)
    second_circuit = full_preparation(second, 1.0)

    prepared_first = Statevector.from_instruction(first_circuit).data

    require(
        np.allclose(prepared_first, first_state, atol=1e-9),
        "Direktna amplitudna priprema i potpuno kolo se razlikuju.",
    )

    overlap_circuit = second_circuit.compose(first_circuit.inverse())
    zero_probability = float(
        Statevector.from_instruction(overlap_circuit).probabilities()[0]
    )
    amplitude_probability = float(
        abs(np.vdot(first_state, second_state)) ** 2
    )

    require(
        np.isclose(
            zero_probability,
            amplitude_probability,
            atol=1e-9,
        ),
        "Preklapanje amplituda nije jednako izlazu kvantnog kola.",
    )

    inverse = np.array([0, 1, 0], dtype=np.int64)
    kernel = np.array([1.0, 0.25, 0.5], dtype=np.float64)

    probability = distribution_from_kernel(kernel, inverse, 2, 8.0)

    raw = np.exp(8.0 * (kernel - np.max(kernel)))
    raw /= raw.sum()
    expected = np.array([raw[0] + raw[2], raw[1]])

    require(
        np.allclose(probability, expected, atol=1e-12),
        "Sabiranje mase ponovljenih kombinacija nije ispravno.",
    )

    boundary = distribution_from_kernel(
        np.zeros(3),
        inverse,
        2,
        32.0,
    )
    require(
        np.allclose(boundary, [2.0 / 3.0, 1.0 / 3.0]),
        "Granični slučaj jednakih kvantnih težina nije ispravan.",
    )

    singleton = distribution_from_kernel(
        np.array([0.4]),
        np.array([0]),
        1,
        8.0,
    )
    require(
        np.allclose(singleton, [1.0]),
        "Jednočlana podrška nije normalizovana.",
    )

    require(
        longest_run([1, 2, 3, 4, 10, 20, 39]) == 4,
        "Provera četiri uzastopna broja nije prošla.",
    )
    require(
        longest_run([1, 2, 3, 4, 5, 20, 39]) == 5,
        "Provera pet uzastopnih brojeva nije prošla.",
    )


def run_file(path):
    draws = read_draws(path)
    features, targets, next_features = history_features(draws)

    transitions = len(targets)
    train_end = int(TRAIN_FRACTION * transitions)
    valid_end = int(VALID_END_FRACTION * transitions)

    require(
        0 < train_end < valid_end < transitions,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    best_key = None
    best_scale = None
    best_beta = None
    best_validation = None

    for angle_scale in ANGLE_SCALES:
        model = QuantumJointModel(
            features[:train_end],
            targets[:train_end],
            angle_scale,
        )

        validation_results = evaluate(
            model,
            features[train_end:valid_end],
            targets[train_end:valid_end],
            BETAS,
        )

        for beta in BETAS:
            metrics = validation_results[float(beta)]
            key = metrics.selection_key()

            # Strogo poređenje čuva determinističan izbor pri izjednačenju.
            if best_key is None or key > best_key:
                best_key = key
                best_scale = float(angle_scale)
                best_beta = float(beta)
                best_validation = metrics

        del model

    require(
        best_validation is not None,
        "Izbor parametara nije završen.",
    )

    # Parametri su sada zaključani.
    # Test se ne koristi za njihov izbor.
    test_model = QuantumJointModel(
        features[:valid_end],
        targets[:valid_end],
        best_scale,
    )

    test_metrics = evaluate(
        test_model,
        features[valid_end:],
        targets[valid_end:],
        (best_beta,),
    )[best_beta]

    del test_model

    # Završno učenje na svim raspoloživim istorijskim prelazima.
    final_model = QuantumJointModel(
        features,
        targets,
        best_scale,
    )

    require(
        final_model.training_count == len(draws) - 1,
        "Završni model nije upotrebio sve istorijske prelaze.",
    )

    next_kernel = final_model.kernel(next_features)[0]
    next_probability = final_model.distribution(next_kernel, best_beta)
    next_combination = final_model.decode(next_probability)

    print_metrics("Validacija", best_validation)
    print_metrics("Test", test_metrics)

    print(
        "NEXT:",
        " ".join(f"{int(number):02d}" for number in next_combination),
    )

    # Kontrola degeneracije. Rezultat se ne menja radi lepšeg ispisa.
    if float(np.ptp(next_kernel)) < 1e-10:
        print(
            "Provera modela: kvantne težine ne razlikuju istorijske ulaze."
        )

    unrestricted_index = int(np.argmax(next_probability))

    if not final_model.allowed[unrestricted_index]:
        print(
            "Provera modela: prvi maksimum ima više od četiri"
            " uzastopna broja; NEXT je dozvoljeni maksimum."
        )

    if DETAILS:
        selected_key = tuple(int(value) for value in next_combination)
        selected_index = final_model.lookup[selected_key]

        print(f"Kola: {len(draws)} | Prelaza: {transitions}")
        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transitions - valid_end}"
        )
        print(
            f"Ugaona skala: {best_scale:g}"
            f" | Beta: {best_beta:g}"
            f" | Podrška: {len(final_model.combinations)}"
        )
        print(
            "Masa NEXT unutar modela:"
            f" {next_probability[selected_index]:.8f}"
        )

    result = {
        "file": path.name,
        "next": tuple(int(value) for value in next_combination),
        "history_hash": hashlib.sha256(draws.tobytes()).hexdigest(),
        "kernel_spread": float(np.ptp(next_kernel)),
    }

    del final_model

    return result


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(result["next"], []).append(result)

    for combination, group in groups.items():
        if len(group) < 2:
            continue

        print()
        print("Provera istog NEXT:", " | ".join(item["file"] for item in group))

        hashes = {item["history_hash"] for item in group}

        if len(hashes) == 1:
            print("Učitane istorije su identične.")
        else:
            print(
                "Istorije se razlikuju; svaki model je učen zasebno."
            )

        if any(item["kernel_spread"] < 1e-10 for item in group):
            print(
                "Najmanje jedan model ne razlikuje istorijske ulaze."
            )
        else:
            print(
                "Kvantne težine razlikuju ulaze; isti maksimum ostaje."
            )

        print(
            "Ova provera sama ne dokazuje prediktivnu vrednost modela."
        )


def main():
    print("V1 — Kvantna uslovna zajednička raspodela")
    print("Qiskit | 5 kubita | amplitude i kvantno preklapanje")
    print("Podrška: cele kombinacije iz trening istorije")

    internal_checks()

    if DETAILS:
        print("Ugrađene matematičke i kvantne provere: prošle.")

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(run_file(path))
        except Exception as error:
            failures.append(path.name)
            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
V1 — Kvantna uslovna zajednička raspodela
Qiskit | 5 kubita | amplitude i kvantno preklapanje
Podrška: cele kombinacije iz trening istorije

loto7_4732_k97.csv
Validacija: pogodaka 1.275/7 | Brier 1.000303 | 7/7 0/710
Test: pogodaka 1.228/7 | Brier 1.000249 | 7/7 0/710
NEXT: 08 16 19 23 29 31 37

loto7_4732_k97_loto_2988.csv
Validacija: pogodaka 1.248/7 | Brier 1.000480 | 7/7 0/448
Test: pogodaka 1.254/7 | Brier 1.000396 | 7/7 0/449
NEXT: 01 06 13 19 29 34 37

loto7_4732_k97_loto_plus_1744.csv
Validacija: pogodaka 1.310/7 | Brier 1.000823 | 7/7 0/261
Test: pogodaka 1.279/7 | Brier 1.000678 | 7/7 0/262
NEXT: 05 13 17 22 26 28 31
"""



"""
Kvantna uslovna zajednička raspodela. 

- Učim zajedničku raspodelu cele kombinacije uslovljenu prethodnim kolima. Tako model obuhvata zavisnosti između brojeva.
- Razlikujem zavisnosti unutar jednog kola od zavisnosti između istorije i sledećeg kola. 

Qiskit računa kvantna stanja iz istorijskih ulaza; njihove amplitude određuju težine u prediktivnoj raspodeli celih kombinacija. 

Raspodela ima podršku u kombinacijama iz trening istorije. 


V1: kvantna uslovna zajednička raspodela. Qiskit simulira amplitudna stanja istorijskih ulaza. Preklapanje tih stanja određuje težine celih kombinacija u prediktivnoj raspodeli. Normalizacija, izbor parametara i izbor maksimuma su klasični.

Ograničenje V1: može izabrati samo kombinaciju koja postoji u trening istoriji. Ne generiše nove kombinacije. To je regresija empirijske raspodele, bez pretpostavke normalnosti i bez projekcije 7 x 39.

Parametri se biraju na validaciji. Test ostaje odvojen. Završni model koristi sve istorijske prelaze. 
"""
