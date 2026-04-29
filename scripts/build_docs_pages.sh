#!/usr/bin/env sh
set -eu

out_dir="${1:-public}"
project_title="${CI_PROJECT_TITLE:-Nemo Switchyard}"

if ! command -v pandoc >/dev/null 2>&1; then
  echo "error: pandoc is required to build docs pages" >&2
  exit 127
fi

render_markdown() {
  input="$1"
  output="$2"
  css_path="$3"
  page_title="$4"

  pandoc "$input" \
    -f gfm \
    -t html5 \
    --standalone \
    --metadata "pagetitle=${page_title}" \
    --css "$css_path" \
    -o "$output"
}

mkdir -p "$out_dir/docs" "$out_dir/assets"

render_markdown README.md "$out_dir/index.html" assets/pandoc.css "$project_title"
render_markdown DEVELOPMENT.md "$out_dir/DEVELOPMENT.html" assets/pandoc.css "Development Guide"

for file in docs/*.md; do
  [ -e "$file" ] || continue
  name="$(basename "$file" .md)"
  render_markdown "$file" "$out_dir/docs/${name}.html" ../assets/pandoc.css "$name"
done

cp -R assets/. "$out_dir/assets/"
cp docs/*.md "$out_dir/docs/"
cp DEVELOPMENT.md "$out_dir/DEVELOPMENT.md"

for file in "$out_dir/index.html" "$out_dir/DEVELOPMENT.html"; do
  sed -i -E \
    -e 's#href="README\.md"#href="index.html"#g' \
    -e 's#href="DEVELOPMENT\.md"#href="DEVELOPMENT.html"#g' \
    -e 's#href="docs/([^"]+)\.md"#href="docs/\1.html"#g' \
    "$file"
done

find "$out_dir/docs" -name "*.html" -exec sed -i -E \
  's#href="([^"/:.][^"]*)\.md"#href="\1.html"#g' {} +
