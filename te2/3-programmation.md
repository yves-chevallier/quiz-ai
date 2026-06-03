/// latex
\clearpage
///

# Programmation

On souhaite implémenter un ^^moniteur^^ `BoundedBuffer<T>` gérant un tampon circulaire (*bounded buffer*) pour la communication entre un producteur et un consommateur. Le tampon doit être thread-safe, avec une capacité fixe, et les opérations de production et de consommation doivent être bloquantes.

La méthode `push` doit ajouter un élément au tampon, en bloquant si le tampon est plein, tandis que la méthode `pop` doit retirer et retourner un élément du tampon, en bloquant si le tampon est vide.

## - { points=5 }

Déclarez la classe template `BoundedBuffer<T>` : ses attributs (synchronisation comprise) et les signatures de `push` et `pop`.

!!! solution { lines=10 }

    ```cpp
    template <typename T>
    class BoundedBuffer {
        std::queue<T> queue_;
        std::mutex mutex_;
        std::condition_variable not_full_;
        std::condition_variable not_empty_;
        const std::size_t capacity_;

    public:
        explicit BoundedBuffer(std::size_t capacity);
        void push(const T& value);
        T pop();
    };
    ```

    | Critère                                              | Points |
    | ---------------------------------------------------- | ------ |
    | File et capacité mémorisée                           | 1      |
    | Mutex de protection                                  | 1      |
    | Deux variables de condition (file pleine / vide)     | 2      |
    | Signatures correctes de `push` / `pop`               | 1      |

## - { points=5 }

Écrivez un `main` qui crée un `BoundedBuffer<int>`, lance un 10 *thread* producteurs et 10 *thread* consommateurs.

!!! solution { lines=fill }

    ```cpp
    --8<--- "assets/main.cpp"
    ```

    | Critère                                          | Points |
    | ------------------------------------------------ | ------ |
    | Création du buffer et des deux threads           | 1      |
    | Producteur / consommateur cohérents              | 1      |
    | `join` des deux threads                          | 1      |

---

## - { points=10 }

Implémentez `push` et `pop` de façon à ce qu'elles soient **bloquantes** et exemptes de condition de course.

!!! solution { lines=fill }

    ```cpp
    --8<--- "assets/buffer.hpp"
    ```

    | Critère                                                       | Points |
    | ------------------------------------------------------------- | ------ |
    | Verrouillage via `std::unique_lock`                           | 1      |
    | `push` attend sur un prédicat « non pleine »                  | 2      |
    | `pop` attend sur un prédicat « non vide »                     | 2      |
    | Notification de l'autre condition après modification          | 2      |
