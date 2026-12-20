// Threads, locks, condition variables, signals and timers

#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define THREADS 8
#define ROUNDS 5000

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
static pthread_barrier_t barrier;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_rwlock_t rwlock = PTHREAD_RWLOCK_INITIALIZER;
static pthread_key_t key;
static sem_t items, space;
static long guarded, initialized, destroyed;
static atomic_long relaxed;
static int queue[4], head, tail;
static _Thread_local int local = 5;

static void initialize(void) { initialized++; }
static void destroy(void *p) { atomic_fetch_add(&relaxed, 0); destroyed++; free(p); }

static void *count(void *arg) {
    long id = (long)arg;
    pthread_once(&once, initialize);
    pthread_setspecific(key, strdup("value"));
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < ROUNDS; i++) {
        pthread_mutex_lock(&lock);
        guarded += id;
        pthread_mutex_unlock(&lock);
        atomic_fetch_add_explicit(&relaxed, 1, memory_order_relaxed);
    }
    local += id;
    // Formatting and allocation exercise the locks inside libc
    char *text;
    asprintf(&text, "%ld/%d", id, local);
    long length = strlen(text);
    free(text);
    return (void *)(id * 100 + length);
}

static void *consume(void *arg) {
    long sum = 0;
    for (int i = 0; i < 1000; i++) {
        sem_wait(&items);
        pthread_mutex_lock(&lock);
        sum += queue[tail++ % 4];
        pthread_mutex_unlock(&lock);
        sem_post(&space);
    }
    return (void *)sum;
}

static int turn;
static void *alternate(void *arg) {
    int me = (int)(long)arg;
    for (int i = 0; i < 200; i++) {
        pthread_mutex_lock(&lock);
        while (turn != me) pthread_cond_wait(&ready, &lock);
        turn = !me;
        pthread_cond_broadcast(&ready);
        pthread_mutex_unlock(&lock);
    }
    return NULL;
}

static void *readers(void *arg) {
    long seen = 0;
    for (int i = 0; i < 500; i++) {
        if (arg && i % 50 == 0) {
            pthread_rwlock_wrlock(&rwlock);
            guarded++;
            pthread_rwlock_unlock(&rwlock);
        } else {
            pthread_rwlock_rdlock(&rwlock);
            seen += guarded >= 0;
            pthread_rwlock_unlock(&rwlock);
        }
    }
    return (void *)seen;
}

static atomic_int cleaned;
static void cleanup(void *arg) { atomic_fetch_add(&cleaned, 1); }
static void *forever(void *arg) {
    pthread_cleanup_push(cleanup, NULL);
    for (;;) sleep(1000);
    pthread_cleanup_pop(1);
    return NULL;
}

// --- Signals ---

static volatile sig_atomic_t caught, alarms;
static volatile double handler_result;
static sigjmp_buf jump;

static void on_signal(int signal, siginfo_t *info, void *context) {
    caught = caught * 100 + signal;
    // Disturb the registers that the interrupted code relies on
    handler_result = signal * 1.5;
    char scratch[256];
    memset(scratch, signal, sizeof scratch);
}
static void on_alarm(int signal) { alarms++; }
static void on_jump(int signal) { siglongjmp(jump, signal); }

// Return from the function that the signal interrupted, with another result
static void on_redirect(int signal, siginfo_t *info, void *context) {
    ucontext_t *uc = context;
    uc->uc_mcontext.__gregs[REG_PC] = uc->uc_mcontext.__gregs[REG_RA];
    uc->uc_mcontext.__gregs[REG_A0] = 1234;
}
// Sends a signal, then loops until the handler changes the program counter
long kill_and_hang(long pid, long signal);
asm(".text\nkill_and_hang: li a7, 129\necall\n1: j 1b\n");

static void *signal_target(void *arg) {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGRTMIN + 1);
    int got = 0;
    sigwait(&set, &got);
    return (void *)(long)(got == SIGRTMIN + 1);
}

int main(void) {
    pthread_t threads[THREADS];
    void *result;

    pthread_key_create(&key, destroy);
    pthread_barrier_init(&barrier, NULL, THREADS);
    for (long i = 0; i < THREADS; i++) {
        int error = pthread_create(&threads[i], NULL, count, (void *)i);
        if (error) { printf("pthread_create: %s\n", strerror(error)); return 1; }
    }
    long total = 0;
    for (int i = 0; i < THREADS; i++) { pthread_join(threads[i], &result); total += (long)result; }
    printf("counters %ld %ld, results %ld, once %ld, destroyed %ld, local %d\n",
           guarded, atomic_load(&relaxed), total, initialized, destroyed, local);

    sem_init(&items, 0, 0);
    sem_init(&space, 0, 4);
    pthread_create(&threads[0], NULL, consume, NULL);
    for (int i = 0; i < 1000; i++) {
        sem_wait(&space);
        pthread_mutex_lock(&lock);
        queue[head++ % 4] = i;
        pthread_mutex_unlock(&lock);
        sem_post(&items);
    }
    pthread_join(threads[0], &result);
    printf("queue %ld\n", (long)result);

    for (long i = 0; i < 2; i++) pthread_create(&threads[i], NULL, alternate, (void *)i);
    for (int i = 0; i < 2; i++) pthread_join(threads[i], NULL);
    printf("turn %d\n", turn);

    guarded = 0;
    for (long i = 0; i < 4; i++) pthread_create(&threads[i], NULL, readers, (void *)i);
    total = 0;
    for (int i = 0; i < 4; i++) { pthread_join(threads[i], &result); total += (long)result; }
    printf("rwlock %ld %ld\n", guarded, total);

    pthread_create(&threads[0], NULL, forever, NULL);
    usleep(1000);
    pthread_cancel(threads[0]);
    pthread_join(threads[0], &result);
    printf("cancelled %d, cleaned %d\n", result == PTHREAD_CANCELED, cleaned);

    // A wait that nothing satisfies must end at its deadline
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 2;
    pthread_mutex_lock(&lock);
    int error = 0;
    while (!error) error = pthread_cond_timedwait(&ready, &lock, &deadline);
    pthread_mutex_unlock(&lock);
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    printf("timed wait: %s, deadline passed %d\n", strerror(error), now.tv_sec >= deadline.tv_sec);
    error = sem_trywait(&items);
    printf("trywait %d %d\n", error, errno == EAGAIN);

    // Signals
    struct sigaction action = { .sa_sigaction = on_signal, .sa_flags = SA_SIGINFO };
    sigaction(SIGUSR1, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
    double before = 1.0 / 3.0;
    raise(SIGUSR1);
    printf("caught %d, handler %.1f, kept %.17g\n", caught, handler_result, before);

    sigset_t block, old, pending;
    sigemptyset(&block);
    sigaddset(&block, SIGUSR1);
    sigaddset(&block, SIGTERM);
    sigprocmask(SIG_BLOCK, &block, &old);
    caught = 0;
    raise(SIGTERM);
    raise(SIGUSR1);
    sigpending(&pending);
    printf("blocked: caught %d, pending %d %d\n", caught, sigismember(&pending, SIGUSR1), sigismember(&pending, SIGTERM));
    sigprocmask(SIG_SETMASK, &old, NULL);
    printf("unblocked: caught %s\n", caught == 1015 || caught == 1510 ? "both" : "wrong");

    stack_t stack = { .ss_sp = malloc(65536), .ss_size = 65536 };
    sigaltstack(&stack, NULL);
    action.sa_flags |= SA_ONSTACK | SA_RESETHAND;
    sigaction(SIGUSR1, &action, NULL);
    caught = 0;
    raise(SIGUSR1);
    sigaction(SIGUSR1, NULL, &action);
    printf("alternate stack: caught %d, reset %d\n", caught, action.sa_handler == SIG_DFL);

    signal(SIGUSR1, on_jump);
    int value = sigsetjmp(jump, 1);
    if (value == 0) raise(SIGUSR1);
    printf("jumped with %d\n", value);

    action.sa_sigaction = on_redirect;
    action.sa_flags = SA_SIGINFO;
    sigaction(SIGUSR2, &action, NULL);
    printf("redirected %ld\n", kill_and_hang(getpid(), SIGUSR2));

    signal(SIGALRM, on_alarm);
    struct itimerval timer = { .it_interval.tv_usec = 1000, .it_value.tv_usec = 1000 };
    setitimer(ITIMER_REAL, &timer, NULL);
    while (alarms < 5) ;                    // The timer interrupts a busy loop
    memset(&timer, 0, sizeof timer);
    setitimer(ITIMER_REAL, &timer, NULL);
    alarm(1);
    int left = sleep(10);                   // ... and a sleeping thread
    printf("alarms %d, woke early %d\n", alarms >= 6, left >= 8);

    sigemptyset(&block);
    sigaddset(&block, SIGRTMIN + 1);
    pthread_sigmask(SIG_BLOCK, &block, NULL);
    pthread_create(&threads[0], NULL, signal_target, NULL);
    usleep(1000);
    pthread_kill(threads[0], SIGRTMIN + 1);
    pthread_join(threads[0], &result);
    printf("sigwait %ld\n", (long)result);

    // A pipe blocks its reader until the writer delivers
    int ends[2];
    pipe(ends);
    char text[16] = { 0 };
    write(ends[1], "pipe", 4);
    close(ends[1]);
    long first = read(ends[0], text, sizeof text), second = read(ends[0], text, sizeof text);
    printf("%s %ld %ld\n", text, first, second);
    return 7;
}
