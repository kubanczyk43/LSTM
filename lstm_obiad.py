import numpy as np

np.random.seed(42)

MEALS     = ['pizza', 'sushi', 'wafle', 'nic_nie_jem']
MEAL_COST = {'pizza': 10, 'sushi': 50, 'wafle': 5, 'nic_nie_jem': 0}
DIST_M    = {'pizza': 1000, 'sushi': 500, 'wafle': 100}
WALK_MPM  = 83.0

TRAVEL_MIN = {m: DIST_M[m] / WALK_MPM for m in DIST_M}
TRAVEL_MIN['nic_nie_jem'] = 0.0

OPEN = {
    'pizza':       ( 0, 24),
    'sushi':       (12, 24),
    'wafle':       (12, 16),
    'nic_nie_jem': ( 0, 24),
}

INITIAL_CASH = 200.0

WEATHER = np.array([
    [18,  0.0,  3],
    [15,  5.0,  8],
    [12, 10.0, 12],
    [20,  0.0,  2],
    [10,  2.0, 15],
    [22,  0.0,  4],
    [ 8,  8.0, 10],
], dtype=float)

CALL_HOURS = [12.0, 11.5, 15.5, 12.0, 16.0, 13.0, 15.8]

TARGETS = [1, 0, 2, 0, 3, 0, 2]

NORM_RANGE = {
    'temp': (-10.0, 40.0),
    'rain': (  0.0, 20.0),
    'wind': (  0.0, 20.0),
    'cash': (  0.0, 200.0),
    'hour': (  0.0, 24.0),
}

def norm(v, lo, hi):
    return (v - lo) / (hi - lo)

def build_x(temp, rain, wind, cash, hour):
    return np.array([
        norm(temp, *NORM_RANGE['temp']),
        norm(rain, *NORM_RANGE['rain']),
        norm(wind, *NORM_RANGE['wind']),
        norm(cash, *NORM_RANGE['cash']),
        norm(hour, *NORM_RANGE['hour']),
    ])

def available(meal, call_hour, cash):
    if cash < MEAL_COST[meal]:
        return False
    if meal == 'nic_nie_jem':
        return True
    arrival = call_hour + TRAVEL_MIN[meal] / 60.0
    o_from, o_to = OPEN[meal]
    return o_from <= arrival < o_to

def cross_entropy(probs, target_oh):
    return float(-np.sum(target_oh * np.log(np.clip(probs, 1e-8, 1.0))))

def build_training_data():
    cash = INITIAL_CASH
    X, Y = [], []
    for day in range(7):
        temp, rain, wind = WEATHER[day]
        hour = CALL_HOURS[day]
        X.append(build_x(temp, rain, wind, cash, hour).reshape(-1, 1))
        oh = np.zeros((4, 1))
        oh[TARGETS[day]] = 1.0
        Y.append(oh)
        cash -= MEAL_COST[MEALS[TARGETS[day]]]
    return X, Y


class LSTM:
    def __init__(self, n_in, n_h, n_out):
        self.n_in  = n_in
        self.n_h   = n_h
        self.n_out = n_out
        nc = n_h + n_in
        s  = np.sqrt(2.0 / nc)

        self.Wf = np.random.randn(n_h, nc) * s
        self.bf = np.ones((n_h, 1))
        self.Wi = np.random.randn(n_h, nc) * s
        self.bi = np.zeros((n_h, 1))
        self.Wg = np.random.randn(n_h, nc) * s
        self.bg = np.zeros((n_h, 1))
        self.Wo = np.random.randn(n_h, nc) * s
        self.bo = np.zeros((n_h, 1))
        self.Wy = np.random.randn(n_out, n_h) * s
        self.by = np.zeros((n_out, 1))

        self._params = [self.Wf, self.bf, self.Wi, self.bi,
                        self.Wg, self.bg, self.Wo, self.bo,
                        self.Wy, self.by]
        self._m = [np.zeros_like(p) for p in self._params]
        self._v = [np.zeros_like(p) for p in self._params]

    @staticmethod
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def softmax(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    def step(self, x_t, h_prev, C_prev):
        hx  = np.vstack([h_prev, x_t])
        f_t = self.sigmoid(self.Wf @ hx + self.bf)
        i_t = self.sigmoid(self.Wi @ hx + self.bi)
        g_t = np.tanh(self.Wg @ hx + self.bg)
        C_t = f_t * C_prev + i_t * g_t
        o_t = self.sigmoid(self.Wo @ hx + self.bo)
        h_t = o_t * np.tanh(C_t)
        probs = self.softmax(self.Wy @ h_t + self.by)

        cache = (hx, f_t, i_t, g_t, C_prev, C_t, o_t, h_t, probs)
        gates = {
            'f  (forgetting - zapominania)': f_t.flatten(),
            'i  (selection  - selekcji)   ': i_t.flatten(),
            'g  (ignoring   - ignorowania)': g_t.flatten(),
            'o  (prediction - predykcji)  ': o_t.flatten(),
        }
        return probs, h_t, C_t, gates, cache

    def backward(self, caches, Y):
        dWf = np.zeros_like(self.Wf)
        dbf = np.zeros_like(self.bf)
        dWi = np.zeros_like(self.Wi)
        dbi = np.zeros_like(self.bi)
        dWg = np.zeros_like(self.Wg)
        dbg = np.zeros_like(self.bg)
        dWo = np.zeros_like(self.Wo)
        dbo = np.zeros_like(self.bo)
        dWy = np.zeros_like(self.Wy)
        dby = np.zeros_like(self.by)

        dh_next = np.zeros((self.n_h, 1))
        dC_next = np.zeros((self.n_h, 1))

        for t in reversed(range(len(caches))):
            hx, f_t, i_t, g_t, C_prev, C_t, o_t, h_t, probs = caches[t]

            dy = probs - Y[t]
            dWy += dy @ h_t.T
            dby += dy

            dh     = self.Wy.T @ dy + dh_next
            tanh_C = np.tanh(C_t)
            do     = dh * tanh_C
            dC     = dh * o_t * (1 - tanh_C ** 2) + dC_next

            df = dC * C_prev
            di = dC * g_t
            dg = dC * i_t
            dC_next = dC * f_t

            df_r = df * f_t * (1 - f_t)
            di_r = di * i_t * (1 - i_t)
            dg_r = dg * (1 - g_t ** 2)
            do_r = do * o_t * (1 - o_t)

            dWf += df_r @ hx.T;  dbf += df_r
            dWi += di_r @ hx.T;  dbi += di_r
            dWg += dg_r @ hx.T;  dbg += dg_r
            dWo += do_r @ hx.T;  dbo += do_r

            dhx     = self.Wf.T @ df_r + self.Wi.T @ di_r + self.Wg.T @ dg_r + self.Wo.T @ do_r
            dh_next = dhx[:self.n_h]

        grads = [dWf, dbf, dWi, dbi, dWg, dbg, dWo, dbo, dWy, dby]
        for g in grads:
            np.clip(g, -5, 5, out=g)
        return grads

    def update_adam(self, grads, t, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        for k, (p, g) in enumerate(zip(self._params, grads)):
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * g ** 2
            m_hat = self._m[k] / (1 - b1 ** t)
            v_hat = self._v[k] / (1 - b2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train(lstm, X, Y, lr=0.01, epochs=2000):
    print(f"{'Epoka':<8} {'Strata':>10}")
    print("-" * 20)
    for epoch in range(1, epochs + 1):
        h = np.zeros((lstm.n_h, 1))
        C = np.zeros((lstm.n_h, 1))
        caches, loss = [], 0.0
        for t in range(7):
            probs, h, C, _, cache = lstm.step(X[t], h, C)
            loss += cross_entropy(probs, Y[t])
            caches.append(cache)
        grads = lstm.backward(caches, Y)
        lstm.update_adam(grads, epoch, lr)
        if epoch in (1, 200, 500, 1000, 1500, 2000):
            print(f"{epoch:<8} {loss:>10.4f}")
    print()


def main():
    SEP  = "=" * 74
    SEP2 = "-" * 74

    print(SEP)
    print("  LSTM z treningiem BPTT - Wybor obiadu studenta przez 7 dni")
    print(SEP)

    print("\n[ETYKIETY TRENINGOWE - oczekiwane odpowiedzi modelu]")
    print(f"  {'Dzien':<7} {'Posilek':<14} {'Pogoda':<20} {'Gotowka':<12} {'Godzina'}")
    print("  " + "-" * 65)
    cash = INITIAL_CASH
    for d in range(7):
        temp, rain, wind = WEATHER[d]
        meal = MEALS[TARGETS[d]]
        h = CALL_HOURS[d]
        h_str = f"{int(h):02d}:{int((h % 1) * 60):02d}"
        print(f"  Dzien {d+1}  {meal:<14} {temp:.0f}C/{rain:.0f}mm/{wind:.0f}m/s{'':<8} {cash:.0f} zl{'':<5} {h_str}")
        cash -= MEAL_COST[meal]

    lstm   = LSTM(n_in=5, n_h=8, n_out=4)
    X_train, Y_train = build_training_data()

    print("\nTrening BPTT + Adam:")
    train(lstm, X_train, Y_train, lr=0.01, epochs=2000)

    print("[SYMULACJA Z WYTRENOWANYM MODELEM]")
    h_prev = np.zeros((8, 1))
    C_prev = np.zeros((8, 1))
    cash   = INITIAL_CASH
    log    = []

    for day in range(7):
        temp, rain, wind = WEATHER[day]
        hour = CALL_HOURS[day]

        print(SEP2)
        h_str = f"{int(hour):02d}:{int((hour % 1) * 60):02d}"
        print(f"  DZIEN {day+1}  |  Wywolanie LSTM: {h_str}  |  Gotowka: {cash:.2f} zl")
        print(f"  Pogoda: temp={temp:.0f}C  opady={rain:.0f}mm  wiatr={wind:.0f}m/s")
        print(SEP2)

        x_t = build_x(temp, rain, wind, cash, hour).reshape(-1, 1)
        print(f"\n  Wektor x_t surowy      : {[temp, rain, wind, cash, hour]}")
        print(f"  Wektor x_t znorm.      : {x_t.flatten().round(4)}")
        print(f"    Indeksy: [temp, opady, wiatr, gotowka, godzina]")

        probs, h_prev, C_prev, gates, _ = lstm.step(x_t, h_prev, C_prev)

        print("\n  Wartosci bram LSTM (statystyki po 8 neuronach):")
        print(f"  {'Brama':<42} {'avg':>7}  {'min':>7}  {'max':>7}")
        print("  " + "-" * 65)
        for name, vals in gates.items():
            print(f"  {name}  {vals.mean():>7.4f}  {vals.min():>7.4f}  {vals.max():>7.4f}")

        print(f"\n  Stan komorki  C_t (avg): {C_prev.mean():.4f}")
        print(f"  Stan ukryty   h_t (avg): {h_prev.mean():.4f}")

        probs_flat = probs.flatten()
        print("\n  Wyjscie LSTM - prawdopodobienstwa klas:")
        avail_list = []
        for i, meal in enumerate(MEALS):
            av = available(meal, hour, cash)
            if av:
                avail_list.append((meal, probs_flat[i]))
            if not av and cash < MEAL_COST[meal]:
                reason = "(brak funduszy)"
            elif not av:
                arr = hour + TRAVEL_MIN.get(meal, 0) / 60.0
                reason = f"(przybycie {arr:.2f}h, otw. {OPEN[meal][0]}-{OPEN[meal][1]})"
            else:
                reason = ""
            tag = "OK" if av else f"NIEDOSTEPNE {reason}"
            print(f"    [{i}] {meal:12s}  p={probs_flat[i]:.6f}  {tag}")

        if avail_list:
            best_meal, best_p = max(avail_list, key=lambda x: x[1])
        else:
            best_meal, best_p = 'nic_nie_jem', 0.0

        cost  = MEAL_COST[best_meal]
        cash -= cost

        print(f"\n  >>> DECYZJA DNIA {day+1}: {best_meal.upper()}")
        print(f"      Prawdopodobienstwo: {best_p:.6f}")
        print(f"      Koszt: {cost} zl  |  Pozostala gotowka: {cash:.2f} zl")

        log.append((day + 1, best_meal, cost, cash, temp, rain, wind, hour))

    print("\n" + SEP)
    print("  PODSUMOWANIE TYGODNIA")
    print(SEP)
    print(f"  {'Dzien':<7}  {'Posilek':<14}  {'Koszt':>5}  {'Saldo':>10}  {'Wywolanie':>10}  Pogoda")
    print("  " + "-" * 70)
    for d, meal, cost, bal, t, r, w, h in log:
        h_str = f"{int(h):02d}:{int((h % 1) * 60):02d}"
        print(f"  Dzien {d}   {meal:<14}  {cost:>3} zl  {bal:>8.2f} zl  {h_str:>10}  {t:.0f}C/{r:.0f}mm/{w:.0f}m/s")

    total_spent = INITIAL_CASH - cash
    print(f"\n  Fundusze startowe : {INITIAL_CASH:.2f} zl")
    print(f"  Wydano lacznie    : {total_spent:.2f} zl")
    print(f"  Pozostalo         : {cash:.2f} zl")
    print(SEP)


if __name__ == '__main__':
    main()
