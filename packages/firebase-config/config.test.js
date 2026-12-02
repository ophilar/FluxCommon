import assert from "node:assert/strict";
import { test } from "node:test";
import { FIREBASE_IDENTITY_FIELDS, inspectFirebaseIdentity } from "./index.js";

const valid = {
  apiKey: "key", authDomain: "example.invalid", projectId: "project",
  storageBucket: "bucket", messagingSenderId: "123", appId: "app",
};

test("accepts complete identity without mutating or normalizing input", () => {
  const identity = Object.freeze({ ...valid, apiKey: " key ", databaseId: "named" });
  assert.deepEqual(inspectFirebaseIdentity(identity), { missing: [], placeholders: [] });
  assert.equal(identity.apiKey, " key ");
});

test("identifies all missing, blank and non-string values", () => {
  for (const field of FIREBASE_IDENTITY_FIELDS) {
    for (const value of [undefined, null, 10, false, "", " \t "]) {
      assert.deepEqual(inspectFirebaseIdentity({ ...valid, [field]: value }).missing, [field]);
    }
  }
  assert.deepEqual(inspectFirebaseIdentity(null).missing, FIREBASE_IDENTITY_FIELDS);
});

test("preserves distinct placeholder policies", () => {
  const config = { ...valid, apiKey: " SET_BY_DEPLOYMENT ", projectId: "demo-project" };
  const exactPlaceholder = (raw) => raw.trim() === "SET_BY_DEPLOYMENT";
  const patternPlaceholder = (raw) => /^(YOUR_|PLACEHOLDER|mock[-_]|test[-_]|demo[-_])|mock|placeholder/i.test(raw);
  assert.deepEqual(inspectFirebaseIdentity(config, { isPlaceholder: exactPlaceholder }).placeholders, ["apiKey"]);
  assert.deepEqual(inspectFirebaseIdentity(config, { isPlaceholder: patternPlaceholder }).placeholders, ["projectId"]);
});
