// These are the identity fields are required by this client identity contract.
export const FIREBASE_IDENTITY_FIELDS = Object.freeze([
  "apiKey", "authDomain", "projectId", "storageBucket", "messagingSenderId", "appId",
]);

export function inspectFirebaseIdentity(identity, { isPlaceholder } = {}) {
  const missing = [];
  const placeholders = [];
  for (const field of FIREBASE_IDENTITY_FIELDS) {
    const value = identity?.[field];
    if (typeof value !== "string" || !value.trim()) {
      missing.push(field);
    } else if (isPlaceholder?.(value, field)) {
      placeholders.push(field);
    }
  }
  return { missing, placeholders };
}
