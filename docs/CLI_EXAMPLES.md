# Three local CLI examples

Run `npm ci` at the repository root first. Each command below uses the bundled sample data or a text argument. The JSON blocks show the beginning of the output, so compare the named fields rather than parsing the excerpts as complete documents.

## List available policies

Use the first preset_id to identify the default policy independently of its display name.

```sh
npm run --silent cli -- presets --json
```

```text
[
  {
    "preset_id": "pareto_research_default",
    "name": "Pareto Frontier Balanced (Default)",
```

## Encode a phrase

The vector contains one score per dimension. For this phrase, physical_vitality scores higher than mindfulness_calm.

```sh
npm run --silent cli -- encode-text "Morning 5K run" --json
```

```text
{
  "text": "Morning 5K run",
  "vector": {
    "mindfulness_calm": 0.14,
    "physical_vitality": 0.4849,
```

## Compare two sample users

Check the entity IDs before comparing scores. The cosine value is under comparison.metrics.

```sh
npm run --silent cli -- compare usr_elena usr_marcus --json
```

```text
{
  "entity_a": "Elena Vance",
  "entity_b": "Marcus Chen",
  "comparison": {
    "entity_a_id": "usr_elena",
    "entity_b_id": "usr_marcus",
    "metrics": {
      "cosine": 0.9801,
```
