---

# Analyse de code

Pour chaque extrait, indiquer le comportement ou la sortie du programme et **justifier** votre réponse.

## - { points=3 }

Donner le résultat affiché par ce code C++ :

```cpp
std::mutex mtx;
int counter = 0;

void increment() {
    for (int i = 0; i < 1000; ++i) {
        std::lock_guard<std::mutex> lock(mtx);
        ++counter;
    }
}

int main() {
    std::thread t1(increment), t2(increment);
    t1.join();
    t2.join();
    std::cout << counter;
}
```

!!! solution { lines=4 }

    `2000` est affiché. Le mutex `mtx` protège l'accès à la variable partagée `counter`, garantissant que les incréments sont atomiques et évitant les conditions de course. Chaque thread effectue 1000 incréments, pour un total de 2000.

## - { points=3 }

Donner le résultat affiché par ce code C++ :

```cpp
using namespace std;

void func(promise<int>&& p) {
    this_thread::sleep_for(chrono::seconds(2));
    p.set_value(42);
}

int main() {
    auto start = chrono::high_resolution_clock::now();
    promise<int> p;
    future<int> future = p.get_future();
    thread t(func, move(p));
    this_thread::sleep_for(chrono::seconds(1));
    future.get();
    t.join();
    auto stop = chrono::high_resolution_clock::now();
    cout << chrono::duration_cast<chrono::seconds>(stop - start).count();
}
```

!!! solution { lines=5 }

    `2` est affiché. Le thread `t` et le thread principal s'exécutent **en parallèle** : leurs sommeils se chevauchent. À `t=0`, `t` démarre et dort 2 s pendant que `main` dort 1 s. À `t=1`, `main` appelle `future.get()` qui se bloque car la valeur n'est pas encore posée. À `t=2`, `func` réveille et exécute `set_value(42)` : `get()` débloque et `join()` retourne. Le temps total écoulé est donc d'environ 2 secondes (et non 1 + 2, car les attentes sont concurrentes).

## - { points=3 }

Quelle est la sortie de ce programme ? Justifier.

```cpp
#include <iostream>
#include <future>
#include <chrono>
#include <thread>

int main() {
    auto f = std::async(std::launch::deferred, [] {
        std::cout << "foo\n";
        return "baz";
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::cout << "bar\n";
    std::cout << f.get() << "\n";
}
```

!!! solution { lines=5 }

    ```text
    bar
    foo
    baz
    ```

    Avec `std::launch::deferred`, la tâche n'est **pas** lancée dans un autre thread : elle est exécutée paresseusement, dans le thread appelant, au moment du premier `f.get()`. Le `sleep_for` ne déclenche donc aucun calcul ; `"bar"` est affiché en premier, puis le `f.get()` exécute la lambda qui affiche `"foo"`, et enfin la valeur retournée `"baz"` est affichée.

## - { points=3 }

Quel problème comporte ce code ? Le corriger.

```cpp
std::mutex a, b;

void f1() {
    std::lock_guard<std::mutex> la(a);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::lock_guard<std::mutex> lb(b);
}

void f2() {
    std::lock_guard<std::mutex> lb(b);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::lock_guard<std::mutex> la(a);
}

int main() {
    std::thread t1(f1), t2(f2);
    t1.join(); t2.join();
}
```

!!! solution { lines=7 }

    Interblocage (*deadlock*) : `f1` acquiert `a` puis attend `b`, tandis que `f2` acquiert `b` puis attend `a`. Les deux threads s'attendent mutuellement (attente circulaire).

    Correction : acquérir les deux mutex de façon atomique avec `std::scoped_lock`, ou imposer un ordre d'acquisition global identique dans les deux fonctions.

    ```cpp
    void f1() { std::scoped_lock lk(a, b); /* ... */ }
    void f2() { std::scoped_lock lk(a, b); /* ... */ }
    ```


## - { points=3 }

Quel risque comporte ce code ? Comment le corriger ?

```cpp
std::mutex m;
std::condition_variable cv;
bool ready = false;

void waiter() {
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [] { return ready; });
    std::cout << "réveillé\n";
}

int main() {
    std::thread t(waiter);
    ready = true;
    cv.notify_one();
    t.join();
}
```

!!! solution { lines=8 }

    La variable partagée `ready` est modifiée **hors du mutex**. Le prédicat protège certes des réveils intempestifs, mais deux problèmes subsistent :

    - **Course de données** sur `ready` : elle est écrite sans verrou pendant que `waiter` la lit sous verrou : comportement indéfini, la mise à jour peut ne jamais devenir visible.
    - **Réveil perdu** : si `ready = true; notify_one()` s'exécute pendant que `waiter` détient le verrou, entre l'évaluation du prédicat (`false`) et le blocage effectif dans `wait`, la notification est perdue et le thread dort indéfiniment.

    Correction : modifier l'état partagé en détenant le mutex, *avant* de notifier :

    ```cpp
    {
        std::lock_guard<std::mutex> lock(m);
        ready = true;
    }
    cv.notify_one();
    ```
