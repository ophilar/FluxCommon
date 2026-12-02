export const FIREBASE_IDENTITY_FIELDS: readonly [
  "apiKey", "authDomain", "projectId", "storageBucket", "messagingSenderId", "appId",
];
export type FirebaseIdentityField = typeof FIREBASE_IDENTITY_FIELDS[number];
export function inspectFirebaseIdentity(
  identity: Partial<Record<FirebaseIdentityField, unknown>> | null | undefined,
  options?: { isPlaceholder?: (raw: string, field: FirebaseIdentityField) => boolean },
): { missing: FirebaseIdentityField[]; placeholders: FirebaseIdentityField[] };
