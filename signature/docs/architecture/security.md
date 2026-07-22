# Security and privacy controls

- Browser authentication uses Supabase email/password sessions.
- FastAPI verifies JWT signature, issuer context, audience, expiry, and subject.
- Database and private object calls forward the caller token; RLS compares every
  owner field with `auth.uid()`.
- Upload routes enforce decoded content, MIME allowlists, byte limits, and image
  quality checks. ZIP import rejects traversal and suspicious compression ratios.
- Signed URLs are short-lived and generated only after owner-scoped access.
- Request IDs are returned to clients and available for audit correlation.
- The service-role key is not part of the application request path.

