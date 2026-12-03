#include "knn.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CSV_LINE_SIZE 16384
#define CSV_MAX_COLUMNS 256

/* Trim whitespace and enclosing quotes. */
static char *cleanField(char *field) {
    while (isspace((unsigned char)*field)) {
        field++;
    }
    char *end = field + strlen(field);
    while (end > field && isspace((unsigned char)end[-1])) {
        end--;
    }
    *end = '\0';

    if (end - field >= 2 &&
        ((field[0] == '"' && end[-1] == '"') ||
         (field[0] == '\'' && end[-1] == '\''))) {
        field++;
        end[-1] = '\0';
    }
    return field;
}

/* Split a record in place, keeping empty fields and quoted separators. */
static size_t splitCsv(char *line, char separator, char **fields, size_t maximum) {
    if (line == NULL || fields == NULL || maximum == 0) {
        return 0;
    }

    size_t count = 1;
    fields[0] = line;
    char quote = '\0';
    char *fieldStart = line;

    for (char *p = line; *p != '\0'; p++) {
        if (*p == '\n' || *p == '\r') {
            *p = '\0';
            break;
        }
        if (quote != '\0') {
            if (*p == quote) {
                if (p[1] == quote) {
                    p++; /* Escaped quote within a field. */
                } else {
                    quote = '\0';
                }
            }
        } else if (*p == separator) {
            *p = '\0';
            if (count == maximum) {
                return 0;
            }
            fields[count++] = p + 1;
            fieldStart = p + 1;
        } else if (*p == '"' || *p == '\'') {
            char *start = fieldStart;
            while (start < p && isspace((unsigned char)*start)) {
                start++;
            }
            if (start == p) {
                quote = *p;
            }
        }
    }
    if (quote != '\0') {
        return 0;
    }
    for (size_t i = 0; i < count; i++) {
        fields[i] = cleanField(fields[i]);
    }
    return count;
}

static int readHeader(FILE *file, char *line, char separator,
                      char **fields, size_t *columnCount) {
    if (fgets(line, CSV_LINE_SIZE, file) == NULL) {
        return -1;
    }
    if (strchr(line, '\n') == NULL && !feof(file)) {
        return -1;
    }
    *columnCount = splitCsv(line, separator, fields, CSV_MAX_COLUMNS);
    if (*columnCount == 0) {
        return -1;
    }

    if (strncmp(fields[0], "\xEF\xBB\xBF", 3) == 0) {
        fields[0] += 3;
    }
    return 0;
}

static int findColumn(char **header, size_t count, const char *name) {
    for (size_t i = 0; i < count; i++) {
        if (strcmp(header[i], name) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int findFeatures(char **header, size_t count,
                        const char *const *names, size_t featureCount,
                        int *indexes) {
    for (size_t i = 0; i < featureCount; i++) {
        indexes[i] = findColumn(header, count, names[i]);
        if (indexes[i] < 0) {
            return -1;
        }
    }
    return 0;
}

static int parseNumber(const char *field, double *result) {
    if (field == NULL || *field == '\0') {
        return -1;
    }
    errno = 0;
    char *end = NULL;
    double value = strtod(field, &end);
    if (end == field || *end != '\0' || errno == ERANGE || !isfinite(value)) {
        return -1;
    }
    *result = value;
    return 0;
}

static int readFeatures(char **fields, const int *indexes,
                        size_t featureCount, double *features) {
    for (size_t i = 0; i < featureCount; i++) {
        if (parseNumber(fields[indexes[i]], &features[i]) != 0) {
            return -1;
        }
    }
    return 0;
}

/*
 * Fit median imputation and z-score scaling on the training rows.
 * Store transformed features separately so each split starts with raw values.
 */
#define MAX_NUMERIC_FEATURES 58

static int compareDoubles(const void *a, const void *b) {
    double left = *(const double *)a;
    double right = *(const double *)b;
    return (left > right) - (left < right);
}

static const double *rawFeatures(const void *item, size_t offset) {
    return (const double *)((const unsigned char *)item + offset);
}

static double *preparedFeatures(void *item, size_t offset) {
    return (double *)((unsigned char *)item + offset);
}

static int canTransform(const Collection *data, size_t dimension,
                        size_t rawOffset, const double *fill,
                        const double *mean, const double *scale) {
    for (const struct ListNode *node = data->head;
         node != NULL; node = node->next) {
        const double *raw = rawFeatures(node->item, rawOffset);
        for (size_t i = 0; i < dimension; i++) {
            double value = isfinite(raw[i]) ? raw[i] : fill[i];
            if (!isfinite((value - mean[i]) / scale[i])) {
                return -1;
            }
        }
    }
    return 0;
}

static void applyTransform(const Collection *data, size_t dimension,
                           size_t rawOffset, size_t xOffset,
                           const double *fill, const double *mean,
                           const double *scale) {
    for (const struct ListNode *node = data->head;
         node != NULL; node = node->next) {
        const double *raw = rawFeatures(node->item, rawOffset);
        double *x = preparedFeatures(node->item, xOffset);
        for (size_t i = 0; i < dimension; i++) {
            double value = isfinite(raw[i]) ? raw[i] : fill[i];
            x[i] = (value - mean[i]) / scale[i];
        }
    }
}

static int prepareNumeric(const Collection *train, const Collection *test,
                          size_t dimension, size_t rawOffset, size_t xOffset) {
    if (train == NULL || test == NULL) {
        return -1;
    }
    if (dimension > MAX_NUMERIC_FEATURES ||
        train->size > SIZE_MAX / sizeof(double)) {
        return -1;
    }

    double *values = NULL;
    if (train->size != 0) {
        values = malloc(train->size * sizeof(*values));
        if (values == NULL) {
            return -1;
        }
    }

    double fill[MAX_NUMERIC_FEATURES];
    double mean[MAX_NUMERIC_FEATURES];
    double scale[MAX_NUMERIC_FEATURES];

    for (size_t i = 0; i < dimension; i++) {
        size_t known = 0;
        for (const struct ListNode *node = train->head;
             node != NULL; node = node->next) {
            double value = rawFeatures(node->item, rawOffset)[i];
            if (isfinite(value)) {
                values[known++] = value;
            }
        }

        if (known == 0) {
            fill[i] = 0.0; // Fallback for an entirely missing training column.
        } else {
            qsort(values, known, sizeof(*values), compareDoubles);
            if (known % 2 == 1) {
                fill[i] = values[known / 2];
            } else {
                /* Halve each term before adding to avoid overflow. */
                fill[i] = values[known / 2 - 1] / 2.0 + values[known / 2] / 2.0;
            }
        }

        // Fit the mean and standard deviation after imputing missing values.
        double sum = 0.0;
        for (const struct ListNode *node = train->head;
             node != NULL; node = node->next) {
            double v = rawFeatures(node->item, rawOffset)[i];
            sum += isfinite(v) ? v : fill[i];
        }
        mean[i] = train->size != 0 ? sum / (double)train->size : 0.0;
        if (!isfinite(mean[i])) {
            free(values);
            return -1;
        }

        double squared = 0.0;
        for (const struct ListNode *node = train->head;
             node != NULL; node = node->next) {
            double v = rawFeatures(node->item, rawOffset)[i];
            double difference = (isfinite(v) ? v : fill[i]) - mean[i];
            squared += difference * difference;
        }
        if (!isfinite(squared)) {
            free(values);
            return -1;
        }
        double sigma = train->size != 0 ? sqrt(squared / (double)train->size) : 1.0;
        scale[i] = sigma > 0.0 ? sigma : 1.0;
    }

    free(values);

    // Validate both splits before writing any transformed values.
    if (canTransform(train, dimension, rawOffset, fill, mean, scale) != 0 ||
        canTransform(test, dimension, rawOffset, fill, mean, scale) != 0) {
        return -1;
    }

    applyTransform(train, dimension, rawOffset, xOffset, fill, mean, scale);
    applyTransform(test, dimension, rawOffset, xOffset, fill, mean, scale);
    return 0;
}

static double squaredDistance(const double *a, const double *b, size_t n) {
    double result = 0.0;
    for (size_t i = 0; i < n; i++) {
        double difference = a[i] - b[i];
        result += difference * difference;
    }
    return result;
}



/* =========================== Pokémon =========================== */

struct Pokemon {
    double raw[8];
    double x[8];
    int legendary;
};

Collection *loadPokemon(const char *path) {
    if (path == NULL) {
        return NULL;
    }
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return NULL;
    }

    char line[CSV_LINE_SIZE];
    char *fields[CSV_MAX_COLUMNS];
    size_t columnCount;
    if (readHeader(file, line, ',', fields, &columnCount) != 0) {
        fclose(file);
        return NULL;
    }

    static const char *const names[8] = {
        "Total", "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed", "Generation"
    };
    int indexes[8];
    int target = findColumn(fields, columnCount, "Legendary");
    if (target < 0 || findFeatures(fields, columnCount, names, 8, indexes) != 0) {
        fclose(file);
        return NULL;
    }

    Collection *data = createList();
    if (data == NULL) {
        fclose(file);
        return NULL;
    }
    while (fgets(line, sizeof(line), file) != NULL) {
        if (strchr(line, '\n') == NULL && !feof(file)) {
            goto error;
        }
        if (line[0] == '\n' || line[0] == '\r') {
            continue;
        }
        size_t count = splitCsv(line, ',', fields, CSV_MAX_COLUMNS);
        if (count != columnCount) {
            continue;
        }
        double values[8];
        if (readFeatures(fields, indexes, 8, values) != 0) {
            continue;
        }
        int legendary;
        if (strcmp(fields[target], "True") == 0) {
            legendary = 1;
        } else if (strcmp(fields[target], "False") == 0) {
            legendary = 0;
        } else {
            continue;
        }

        struct Pokemon *pokemon = malloc(sizeof(*pokemon));
        if (pokemon == NULL) {
            goto error;
        }
        memcpy(pokemon->raw, values, sizeof(values));
        memcpy(pokemon->x, values, sizeof(values));
        pokemon->legendary = legendary;
        if (appendListItem(data, pokemon) != 0) {
            free(pokemon);
            goto error;
        }
    }
    if (ferror(file)) {
        goto error;
    }
    if (fclose(file) != 0) {
        freeList(data, freePokemon);
        return NULL;
    }
    return data;

error:
    freeList(data, freePokemon);
    fclose(file);
    return NULL;
}

int preparePokemon(const Collection *train, const Collection *test) {
    return prepareNumeric(train, test, 8,
                          offsetof(struct Pokemon, raw),
                          offsetof(struct Pokemon, x));
}

double pokemonDistance(const void *a, const void *b) {
    if (a == NULL || b == NULL) {
        return NAN;
    }
    const struct Pokemon *left = a;
    const struct Pokemon *right = b;
    return squaredDistance(left->x, right->x, 8);
}

int pokemonClass(const void *item) {
    return item == NULL ? -1 : ((const struct Pokemon *)item)->legendary;
}

void freePokemon(void *item) {
    free(item);
}

/* ========================= Speed Dating ========================= */

struct SpeedDating {
    double raw[58];
    double x[58];
    int match;
};

/* Numeric features exclude the target, both decision fields, and binned copies. */
static const char *const speedFeatures[58] = {
    "age", "age_o", "samerace", "importance_same_race", "importance_same_religion",
    "pref_o_attractive", "pref_o_sincere", "pref_o_intelligence", "pref_o_funny",
    "pref_o_ambitious", "pref_o_shared_interests",
    "attractive_o", "sinsere_o", "intelligence_o", "funny_o",
    "ambitous_o", "shared_interests_o",
    "attractive_important", "sincere_important", "intellicence_important",
    "funny_important", "ambtition_important", "shared_interests_important",
    "attractive", "sincere", "intelligence", "funny", "ambition",
    "attractive_partner", "sincere_partner", "intelligence_partner", "funny_partner",
    "ambition_partner", "shared_interests_partner",
    "sports", "tvsports", "exercise", "dining", "museums", "art", "hiking", "gaming",
    "clubbing", "reading", "tv", "theater", "movies", "concerts", "music", "shopping",
    "yoga", "interests_correlate", "expected_happy_with_sd_people",
    "expected_num_interested_in_me", "expected_num_matches", "like", "guess_prob_liked", "met"
};

Collection *loadSpeedDating(const char *path) {
    if (path == NULL) {
        return NULL;
    }
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return NULL;
    }

    char line[CSV_LINE_SIZE];
    char *fields[CSV_MAX_COLUMNS];
    size_t columnCount;
    if (readHeader(file, line, ',', fields, &columnCount) != 0) {
        fclose(file);
        return NULL;
    }

    int indexes[58];
    int target = findColumn(fields, columnCount, "match");
    if (target < 0 || findFeatures(fields, columnCount, speedFeatures, 58, indexes) != 0) {
        fclose(file);
        return NULL;
    }

    Collection *data = createList();
    if (data == NULL) {
        fclose(file);
        return NULL;
    }
    while (fgets(line, sizeof(line), file) != NULL) {
        if (strchr(line, '\n') == NULL && !feof(file)) {
            goto error;
        }
        if (line[0] == '\n' || line[0] == '\r') {
            continue;
        }
        size_t count = splitCsv(line, ',', fields, CSV_MAX_COLUMNS);
        if (count != columnCount) {
            continue;
        }
        double values[58];
        int invalid = 0;
        for (size_t i = 0; i < 58; i++) {
            const char *field = fields[indexes[i]];
            if (*field == '\0') {
                values[i] = NAN;
            } else if (parseNumber(field, &values[i]) != 0) {
                invalid = 1;
                break;
            }
        }
        if (invalid) {
            continue;
        }
        double match;
        if (parseNumber(fields[target], &match) != 0 ||
            (match != 0.0 && match != 1.0)) {
            continue;
        }

        struct SpeedDating *person = malloc(sizeof(*person));
        if (person == NULL) {
            goto error;
        }
        memcpy(person->raw, values, sizeof(values));
        for (size_t i = 0; i < 58; i++) {
            person->x[i] = isfinite(values[i]) ? values[i] : 0.0;
        }
        person->match = (int)match;
        if (appendListItem(data, person) != 0) {
            free(person);
            goto error;
        }
    }
    if (ferror(file)) {
        goto error;
    }
    if (fclose(file) != 0) {
        freeList(data, freeSpeedDating);
        return NULL;
    }
    return data;

error:
    freeList(data, freeSpeedDating);
    fclose(file);
    return NULL;
}

int prepareSpeedDating(const Collection *train, const Collection *test) {
    return prepareNumeric(train, test, 58,
                          offsetof(struct SpeedDating, raw),
                          offsetof(struct SpeedDating, x));
}

double speedDatingDistance(const void *a, const void *b) {
    if (a == NULL || b == NULL) {
        return NAN;
    }
    const struct SpeedDating *left = a;
    const struct SpeedDating *right = b;
    return squaredDistance(left->x, right->x, 58);
}

int speedDatingClass(const void *item) {
    return item == NULL ? -1 : ((const struct SpeedDating *)item)->match;
}

void freeSpeedDating(void *item) {
    free(item);
}

/* ======================= Student Performance ======================= */

struct Student {
    double raw[13];
    double x[13];
    int passed;
};

Collection *loadStudents(const char *path) {
    if (path == NULL) {
        return NULL;
    }
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return NULL;
    }

    char line[CSV_LINE_SIZE];
    char *fields[CSV_MAX_COLUMNS];
    size_t columnCount;
    if (readHeader(file, line, ';', fields, &columnCount) != 0) {
        fclose(file);
        return NULL;
    }

    static const char *const names[13] = {
        "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
        "freetime", "goout", "Dalc", "Walc", "health", "absences"
    };
    int indexes[13];
    int target = findColumn(fields, columnCount, "G3");
    if (target < 0 || findFeatures(fields, columnCount, names, 13, indexes) != 0) {
        fclose(file);
        return NULL;
    }

    Collection *data = createList();
    if (data == NULL) {
        fclose(file);
        return NULL;
    }
    while (fgets(line, sizeof(line), file) != NULL) {
        if (strchr(line, '\n') == NULL && !feof(file)) {
            goto error;
        }
        if (line[0] == '\n' || line[0] == '\r') {
            continue;
        }
        size_t count = splitCsv(line, ';', fields, CSV_MAX_COLUMNS);
        if (count != columnCount) {
            continue;
        }
        double values[13];
        if (readFeatures(fields, indexes, 13, values) != 0) {
            continue;
        }
        double grade;
        if (parseNumber(fields[target], &grade) != 0) {
            continue;
        }

        struct Student *student = malloc(sizeof(*student));
        if (student == NULL) {
            goto error;
        }
        memcpy(student->raw, values, sizeof(values));
        memcpy(student->x, values, sizeof(values));
        student->passed = grade >= 10.0 ? 1 : 0;
        if (appendListItem(data, student) != 0) {
            free(student);
            goto error;
        }
    }
    if (ferror(file)) {
        goto error;
    }
    if (fclose(file) != 0) {
        freeList(data, freeStudent);
        return NULL;
    }
    return data;

error:
    freeList(data, freeStudent);
    fclose(file);
    return NULL;
}

int prepareStudents(const Collection *train, const Collection *test) {
    return prepareNumeric(train, test, 13,
                          offsetof(struct Student, raw),
                          offsetof(struct Student, x));
}

double studentDistance(const void *a, const void *b) {
    if (a == NULL || b == NULL) {
        return NAN;
    }
    const struct Student *left = a;
    const struct Student *right = b;
    return squaredDistance(left->x, right->x, 13);
}

int studentClass(const void *item) {
    return item == NULL ? -1 : ((const struct Student *)item)->passed;
}

void freeStudent(void *item) {
    free(item);
}
