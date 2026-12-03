#include "knn.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define RUN_COUNT 10
#define K_COUNT 5

enum {
    ACCURACY,
    PRECISION,
    RECALL,
    F1,
    TEST_MS,
    PER_OBJECT_US,
    METRIC_COUNT
};

struct DatasetConfig {
    const char *name;
    const char *path;

    Collection *(*load)(const char *path);
    int (*prepare)(const Collection *train,
                   const Collection *test);

    DistanceFn distance;
    ClassFn getClass;
    FreeFn freeItem;
};

static const size_t kValues[K_COUNT] = {1, 3, 5, 7, 9};

static int benchmarkDataset(const struct DatasetConfig *config) {
    double results[K_COUNT][METRIC_COUNT][RUN_COUNT] = {{{0}}};

    clock_t loadStart = clock();
    Collection *data = config->load(config->path);
    clock_t loadEnd = clock();

    if (data == NULL) {
        fprintf(stderr, "Could not load %s. Run `make data` from the project root.\n",
                config->path);
        return -1;
    }

    if (data->size == 0) {
        fprintf(stderr, "%s contains no usable records.\n", config->name);
        freeList(data, config->freeItem);
        return -1;
    }

    size_t positive = 0;
    const struct ListNode *node = data->head;
    while (node != NULL) {
        if (config->getClass(node->item) == 1) {
            positive++;
        }
        node = node->next;
    }

    printf("\n## %s\n", config->name);
    printf("Records: %zu\n", data->size);
    printf("Positive class: %zu (%.1f%%)\n",
           positive, 100.0 * positive / data->size);
    if (loadStart != (clock_t)-1 && loadEnd != (clock_t)-1) {
        printf("Load: %.3f ms\n", 1000.0 * (loadEnd - loadStart) / CLOCKS_PER_SEC);
    }
    printf("Seeds: 1..%d\n", RUN_COUNT);

    for (int run = 0; run < RUN_COUNT; run++) {
        unsigned long long seed = (unsigned long long)(run + 1);

        Collection *train = NULL;
        Collection *test = NULL;
        int *actual = NULL;
        int *predicted = NULL;

        if (splitCollection(data, 0.75, seed,
                            config->getClass,
                            &train, &test) != 0) {
            goto runError;
        }

        if (config->prepare(train, test) != 0) {
            goto runError;
        }

        size_t testSize = test->size;

        if (testSize == 0 ||
            testSize > SIZE_MAX / sizeof(int)) {
            goto runError;
        }

        if (run == 0) {
            printf("Train: %zu, Test: %zu\n",
                   train->size, test->size);
        }

        actual = malloc(testSize * sizeof(*actual));
        predicted = malloc(testSize * sizeof(*predicted));

        if (actual == NULL || predicted == NULL) {
            goto runError;
        }

        node = test->head;
        size_t index = 0;

        while (node != NULL) {
            actual[index++] = config->getClass(node->item);
            node = node->next;
        }

        for (int ki = 0; ki < K_COUNT; ki++) {
            size_t k = kValues[ki];

            // Time classification separately from splitting and preprocessing.
            clock_t start = clock();

            node = test->head;
            index = 0;

            while (node != NULL) {
                int prediction = predictKnn(
                    train,
                    node->item,
                    k,
                    config->distance,
                    config->getClass
                );

                if (prediction < 0) {
                    goto runError;
                }

                predicted[index++] = prediction;
                node = node->next;
            }

            clock_t finish = clock();

            if (start == (clock_t)-1 ||
                finish == (clock_t)-1) {
                goto runError;
            }

            double seconds = (double)(finish - start)
                             / CLOCKS_PER_SEC;

            struct Metrics m =
                computeMetrics(actual, predicted, testSize);

            results[ki][ACCURACY][run] = m.accuracy;
            results[ki][PRECISION][run] = m.precision;
            results[ki][RECALL][run] = m.recall;
            results[ki][F1][run] = m.f1;

            results[ki][TEST_MS][run] = seconds * 1000.0;

            results[ki][PER_OBJECT_US][run] =
                seconds * 1000000.0 / testSize;
        }

        free(actual);
        free(predicted);

        // The train and test lists borrow their records from data.
        freeList(train, NULL);
        freeList(test, NULL);

        continue;

runError:
        fprintf(stderr, "%s failed at seed %llu.\n", config->name, seed);

        free(actual);
        free(predicted);
        freeList(train, NULL);
        freeList(test, NULL);
        freeList(data, config->freeItem);

        return -1;
    }

    printf("\n");
    printf("| k | Accuracy | Precision | Recall | F1 | "
           "Test, ms | Per object, us |\n");
    printf("|---|---|---|---|---|---|---|\n");

    for (int ki = 0; ki < K_COUNT; ki++) {

        double mean[METRIC_COUNT];
        double std[METRIC_COUNT];

        for (int metric = 0; metric < METRIC_COUNT; metric++) {
            if (computeMeanStd(results[ki][metric],
                               RUN_COUNT,
                               &mean[metric],
                               &std[metric]) != 0) {
                freeList(data, config->freeItem);
                return -1;
            }
        }

        printf("| %zu", kValues[ki]);

        for (int metric = 0; metric < METRIC_COUNT; metric++) {
            printf(" | %.3f +/- %.3f",
                   mean[metric], std[metric]);
        }

        printf(" |\n");
    }

    freeList(data, config->freeItem);

    return 0;
}

int main(void) {
    const struct DatasetConfig datasets[] = {
        {
            "Pokemon",
            "data/pokemon.csv",
            loadPokemon,
            preparePokemon,
            pokemonDistance,
            pokemonClass,
            freePokemon
        },
        {
            "Speed Dating",
            "data/speed_dating.csv",
            loadSpeedDating,
            prepareSpeedDating,
            speedDatingDistance,
            speedDatingClass,
            freeSpeedDating
        },
        {
            "Student Performance",
            "data/student.csv",
            loadStudents,
            prepareStudents,
            studentDistance,
            studentClass,
            freeStudent
        }
    };

    size_t count = sizeof(datasets) / sizeof(datasets[0]);

    printf("kNN benchmark\n");
    printf("Train: 75%%, Test: 25%%\n");
    printf("Runs: %d\n", RUN_COUNT);

    for (size_t i = 0; i < count; i++) {
        if (benchmarkDataset(&datasets[i]) != 0) {
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}
