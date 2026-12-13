# Configuration and secrets

Credentials are no longer stored in this repository. Set these environment variables (locally in your shell or a git-ignored `.env` file, and in your hosting provider's settings, e.g. Vercel → Project → Settings → Environment Variables):

- `API_KEY`

See `.env.example` for the list. Any credential that was previously committed must be treated as leaked and rotated.
