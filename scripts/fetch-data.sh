#!/bin/sh
set -eu

pokemon_hash=02eabc49d3c70bc1e150891bdb9acb254910adfdfc12a6020c7b7117b2eca32f
speed_dating_hash=5f16a947d24289d548b89cb38878ca01e93ce01070ecb76f30b3a98d85bcdcbf
student_hash=e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80

matches() {
    [ -f "$2" ] || return 1
    if command -v sha256sum >/dev/null 2>&1; then
        checksum=$(sha256sum "$2") || return 1
    else
        checksum=$(shasum -a 256 "$2") || return 1
    fi
    [ "${checksum%% *}" = "$1" ]
}

stage_csv() {
    url=$1
    expected_hash=$2
    name=$3
    if ! matches "$expected_hash" "data/$name"; then
        curl -fsSL --retry 2 "$url" -o "$staging/$name"
        if ! matches "$expected_hash" "$staging/$name"; then
            printf 'Checksum mismatch for %s\n' "$name" >&2
            exit 1
        fi
    fi
}

mkdir -p data
staging=$(mktemp -d data/.download.XXXXXX)
trap 'rm -rf "$staging"' EXIT
trap 'exit 1' HUP INT TERM

stage_csv 'https://raw.githubusercontent.com/yangobeil/Pokemon-legendaries/master/Pokemon.csv' "$pokemon_hash" pokemon.csv
stage_csv 'https://raw.githubusercontent.com/datasets/speed-dating/main/data/speed-dating.csv' "$speed_dating_hash" speed_dating.csv

if ! matches "$student_hash" data/student.csv; then
    curl -fsSL --retry 2 'https://archive.ics.uci.edu/static/public/320/student+performance.zip' -o "$staging/student-uci.zip"
    unzip -p "$staging/student-uci.zip" student.zip > "$staging/student.zip"
    unzip -p "$staging/student.zip" student-mat.csv > "$staging/student.csv"
    if ! matches "$student_hash" "$staging/student.csv"; then
        printf 'Checksum mismatch for student.csv\n' >&2
        exit 1
    fi
fi

for name in pokemon.csv speed_dating.csv student.csv; do
    if [ -f "$staging/$name" ]; then
        mv "$staging/$name" "data/$name"
    fi
done

printf 'Verified all three benchmark datasets.\n'
