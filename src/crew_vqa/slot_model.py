"""Compilazione esatta in termini QUBO triangolari. Nessuna libreria esterna.

emit(i,j,c) aggiunge c*x_i*x_j. Sommare gli eventuali duplicati.
Per valutare l'energia aggiungere anche encoding.offset.
"""
from collections import defaultdict


class Encoding:
    def __init__(self, emit, n, trace=False):
        self.emit = emit
        self.penalty = n + 1
        self.offset = 0
        self.size = 0
        self.inputs = []
        self.trace = [] if trace else None
        self.decoder = None

    def _new(self):
        v = self.size
        self.size += 1
        return v

    def input(self):
        v = self._new()
        self.inputs.append(v)
        return v

    def _term(self, a, b, weight):
        self.emit(min(a, b), max(a, b), weight * self.penalty)

    def negate(self, a):
        if type(a) is bool:
            return not a
        z = self._new()
        if self.trace is not None:
            self.trace.append((z, a, None))
        # (a + z - 1)^2
        self.offset += self.penalty
        self._term(a, a, -1)
        self._term(z, z, -1)
        self._term(a, z, 2)
        return z

    def both(self, a, b):
        if type(a) is bool:
            return b if a else False
        if type(b) is bool:
            return a if b else False
        if a == b:
            return a
        z = self._new()
        if self.trace is not None:
            self.trace.append((z, a, b))
        # ab - 2az - 2bz + 3z
        self._term(a, b, 1)
        self._term(a, z, -2)
        self._term(b, z, -2)
        self._term(z, z, 3)
        return z

    def either(self, a, b):
        if type(a) is bool:
            return True if a else b
        if type(b) is bool:
            return True if b else a
        if a == b:
            return a
        z = self._new()
        if self.trace is not None:
            self.trace.append((z, a, b, "or"))
        # a+b+z+ab-2az-2bz, zero sse z = a OR b
        for v in (a, b, z):
            self._term(v, v, 1)
        self._term(a, b, 1)
        self._term(a, z, -2)
        self._term(b, z, -2)
        return z

    def require(self, a):
        if type(a) is bool:
            if not a:
                self.offset += self.penalty
        else:
            self.offset += self.penalty
            self._term(a, a, -1)

    def implies(self, a, b):
        self.require(self.either(self.negate(a), b))

    def select(self, c, a, b):
        if type(c) is bool:
            return a if c else b
        if type(a) is type(b) and a == b:
            return a
        return self.either(self.both(c, a), self.both(self.negate(c), b))

    def equal(self, a, b):
        result = True
        for x, y in zip(a, b):
            result = self.both(result, self.select(x, y, self.negate(y)))
        return result

    def less(self, a, b):
        # Confronto di parole big-endian, dal bit meno significativo.
        result = False
        for x, y in zip(reversed(a), reversed(b)):
            result = self.select(x, self.both(y, result), self.either(y, result))
        return result

    def complete(self, bits):
        """Test con trace=True. Completa le ancille di un input dato."""
        if self.trace is None or len(bits) != len(self.inputs):
            raise ValueError("Occorrono trace=True e tutti i bit di input")
        out = [0] * self.size
        for i, bit in zip(self.inputs, bits):
            out[i] = int(bit)
        for gate in self.trace:
            z, a, b = gate[:3]
            if len(gate) == 4:
                out[z] = out[a] | out[b]
            else:
                out[z] = 1 - out[a] if b is None else out[a] * out[b]
        return out

    def decode(self, sample):
        """Legge le variabili decisionali. Nessuna riparazione della soluzione."""
        return self.decoder(sample)


def cover_qubo(pool, emit, trace=False):
    """Una variabile per turno. Vincoli OR locali senza espansioni quadratiche."""
    c = Encoding(emit, len(pool.graph.nodes), trace)
    columns, rows = pool.incidence()
    x = [c.input() for _ in columns]
    for v in x:
        emit(v, v, 1)
    for ids in rows.values():
        if not ids:
            raise ValueError("Corsa non copribile")
        active = x[ids[0]]
        if len(ids) == 1:
            c.require(active)
            continue
        for j in ids[1:-1]:
            active = c.either(active, x[j])
        # L'ultimo OR è un vincolo. (1-a)(1-b) evita un'ancilla.
        b = x[ids[-1]]
        c.offset += c.penalty
        c._term(active, active, -1)
        c._term(b, b, -1)
        c._term(active, b, 1)
    c.decoder = lambda sample: [path for j, path in enumerate(columns) if sample[x[j]]]
    return c


def _word(value, width):
    return tuple(bool(value & (1 << j)) for j in reversed(range(width)))


def _sort(c, rows, key_length):
    """Rete bitonica. La dimensione dell'array è una potenza di due."""
    size = 2
    while size <= len(rows):
        step = size // 2
        while step:
            for i in range(len(rows)):
                j = i ^ step
                if i < j:
                    x, y = rows[i], rows[j]
                    lo, hi = (x, y) if i & size else (y, x)
                    swap = c.less(lo[:key_length], hi[:key_length])
                    rows[i] = tuple(c.select(swap, b, a) for a, b in zip(x, y))
                    rows[j] = tuple(c.select(swap, a, b) for a, b in zip(x, y))
            step //= 2
        size *= 2


class SlotModel:
    """Modello implicito: al più N persone, al più D corse per persona."""
    mode = "slots"

    def __init__(self, index, candidates, budget):
        self.candidates, self.budget = candidates, budget
        self.graph = index.graph
        self.cyclic = index.cycle_bound is not None
        # D = lunghezza del cammino temporale più lungo, anche aperto.
        events = [(t, 1, i) for i, t in index.dep.items()]
        events += [(t, 0, i) for i, t in index.arr.items()]
        best, length = defaultdict(int), {}
        for _, departure, i in (sorted(events) if index.cycle_bound is None else []):
            r = self.graph.nodes[i]
            if departure:
                length[i] = best[r.dep_station] + 1
            else:
                best[r.arr_station] = max(best[r.arr_station], length[i])
        self.width = (index.cycle_bound if index.cycle_bound is not None
                      else max(length.values(), default=0))
        times = {t: j for j, t in enumerate(sorted({t for t, _, _ in events}), 1)}
        stations = self.graph.station_index
        self.ids = [None] + list(self.graph.nodes)
        self.w = max(len(self.ids), len(times), len(stations)).bit_length()
        self.records = {None: (False,) * (5*self.w)}
        for j, i in enumerate(self.ids[1:], 1):
            r = self.graph.nodes[i]
            data = (j, 1+stations[r.dep_station], 1+stations[r.arr_station],
                    times[index.dep[i]], times[index.arr[i]])
            self.records[i] = sum((_word(v, self.w) for v in data), ())

    def bits(self, plan):
        """Codifica un piano come input del circuito, utile per i test."""
        n = len(self.graph.nodes)
        if len(plan) > n or any(len(p) > self.width for p in plan):
            raise ValueError("Piano troppo lungo")
        return [v for p in list(plan) + [()]*(n-len(plan))
                for i in list(p) + [None]*(self.width-len(p)) for v in self.records[i]]

    def qubo(self, emit, trace=False):
        """Compila le assegnazioni senza enumerare i turni. Può usare molte ancille."""
        n, w = len(self.graph.nodes), self.w
        c = Encoding(emit, n, trace)
        zero = (False,)*w
        # Record: ID denso, tag (0 riferimento, 1 slot), partenza, arrivo, orari.
        rows = [r[:w] + (False,) + r[w:] for r in self.records.values()]
        people = []
        for _ in range(n):
            person = []
            for j in range(self.width):
                word = tuple(c.input() for _ in range(5*w))
                rows.append(word[:w] + (True,) + word[w:])
                rid, dep, arr, t, u = (word[q*w:(q+1)*w] for q in range(5))
                active = c.negate(c.equal(rid, zero))
                if j == 0:
                    emit(active, active, 1)
                    home = dep
                else:
                    c.implies(active, prev_active)
                    c.implies(active, c.equal(prev_arr, dep))
                    c.implies(active, c.negate(c.less(t, prev_time)))
                    last = c.both(prev_active, c.negate(active))
                    c.implies(last, c.equal(prev_arr, home))
                prev_arr, prev_time, prev_active = arr, u, active
                person.append(rid)
            c.implies(prev_active, c.equal(prev_arr, home))
            if self.cyclic:
                # A parità di minuto una persona non ripete la stessa corsa.
                # Ordinamento per ID con padding a zero e confronto fra vicini.
                ordered = person + [zero]*((1 << (len(person)-1).bit_length())-len(person))
                _sort(c, ordered, w)
                for a, b in zip(ordered, ordered[1:]):
                    c.implies(c.equal(a, b), c.equal(a, zero))
            people.append(person)

        rows.extend([rows[0]] * ((1 << (len(rows)-1).bit_length()) - len(rows)))
        _sort(c, rows, w+1)
        for j, row in enumerate(rows):
            query = row[w]
            if j:
                prev = rows[j-1]
                same = c.equal(row[:w]+row[w+1:], prev[:w]+prev[w+1:])
                c.implies(query, same)
            else:
                c.require(c.negate(query))
            reference = c.both(c.negate(query), c.negate(c.equal(row[:w], zero)))
            covered = c.equal(row[:w], rows[j+1][:w]) if j+1 < len(rows) else False
            c.implies(reference, covered)

        def decode(sample):
            plan = []
            for person in people:
                path = []
                for word in person:
                    v = sum(int(sample[x]) << j for j, x in enumerate(reversed(word)))
                    if v:
                        if v >= len(self.ids):
                            raise ValueError("ID di corsa fuori dominio")
                        path.append(self.ids[v])
                if path:
                    plan.append(tuple(path))
            return plan
        c.decoder = decode
        return c
