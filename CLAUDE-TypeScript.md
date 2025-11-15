# TypeScript Best Practices - CLAUDE Guide

## TypeScript Configuration

### tsconfig.json Strict Mode
```json
{
  "compilerOptions": {
    "strict": true,
    "target": "ES2020",
    "module": "ESNext",
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "moduleResolution": "bundler",
    "esModuleInterop": true,
    "skipLibCheck": true,
    "forceConsistentCasingInFileNames": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noImplicitReturns": true,
    "noFallthroughCasesInSwitch": true,
    "allowSyntheticDefaultImports": true,
    "outDir": "./dist",
    "rootDir": "./src",
    "baseUrl": ".",
    "paths": {
      "@/*": ["src/*"]
    }
  },
  "include": ["src/**/*"],
  "exclude": ["node_modules", "dist"]
}
```

## Type System Best Practices

### 1. Prefer Interfaces Over Types for Objects
```typescript
// Good - interface for object shapes
interface User {
  id: string;
  name: string;
  email: string;
  createdAt: Date;
}

// Use type for unions, intersections, primitives
type Status = 'pending' | 'active' | 'inactive';
type ID = string | number;
type UserWithStatus = User & { status: Status };
```

### 2. Use Proper Type Annotations
```typescript
// Good - explicit return types
function calculateTotal(items: Item[]): number {
  return items.reduce((sum, item) => sum + item.price, 0);
}

// Good - explicit parameter types
const processUser = (user: User): Promise<void> => {
  // implementation
};

// Avoid implicit any
// Bad
function getData(id) {  // id: any
  return fetch(`/api/${id}`);
}
```

### 3. Leverage Type Inference Where Appropriate
```typescript
// Good - let TypeScript infer simple types
const count = 10;  // number
const name = "Alice";  // string
const users = [{ id: 1, name: "Bob" }];  // { id: number; name: string; }[]

// Good - be explicit with complex types
const config: AppConfig = {
  apiUrl: process.env.API_URL,
  timeout: 5000,
  retries: 3
};
```

### 4. Use Union Types and Discriminated Unions
```typescript
// Union types
type Result = Success | Error;

// Discriminated unions
interface Success {
  type: 'success';
  data: any;
}

interface Error {
  type: 'error';
  message: string;
  code: number;
}

type ApiResponse = Success | Error;

function handleResponse(response: ApiResponse) {
  if (response.type === 'success') {
    // TypeScript knows response is Success here
    console.log(response.data);
  } else {
    // TypeScript knows response is Error here
    console.error(response.message);
  }
}
```

### 5. Utility Types
```typescript
interface User {
  id: string;
  name: string;
  email: string;
  password: string;
}

// Pick - select specific properties
type PublicUser = Pick<User, 'id' | 'name' | 'email'>;

// Omit - exclude specific properties
type UserWithoutPassword = Omit<User, 'password'>;

// Partial - make all properties optional
type UpdateUser = Partial<User>;

// Required - make all properties required
type CompleteUser = Required<Partial<User>>;

// Readonly - make all properties readonly
type ImmutableUser = Readonly<User>;

// Record - create object type with specific keys
type UserRoles = Record<string, 'admin' | 'user' | 'guest'>;

// ReturnType - extract return type
type UserResult = ReturnType<typeof getUser>;

// Parameters - extract parameters
type UserParams = Parameters<typeof createUser>;
```

### 6. Generics
```typescript
// Generic function
function identity<T>(value: T): T {
  return value;
}

// Generic interface
interface ApiResponse<T> {
  data: T;
  status: number;
  message: string;
}

// Generic class
class DataStore<T> {
  private data: T[] = [];

  add(item: T): void {
    this.data.push(item);
  }

  get(index: number): T | undefined {
    return this.data[index];
  }

  getAll(): T[] {
    return [...this.data];
  }
}

// Constrained generics
interface HasId {
  id: string;
}

function findById<T extends HasId>(items: T[], id: string): T | undefined {
  return items.find(item => item.id === id);
}

// Multiple type parameters
function merge<T, U>(obj1: T, obj2: U): T & U {
  return { ...obj1, ...obj2 };
}
```

## Code Organization

### 1. Module Structure
```typescript
// types.ts
export interface User {
  id: string;
  name: string;
  email: string;
}

export type UserRole = 'admin' | 'user' | 'guest';

// constants.ts
export const API_BASE_URL = process.env.API_URL || 'http://localhost:3000';
export const MAX_RETRIES = 3;
export const TIMEOUT_MS = 5000;

// userService.ts
import { User, UserRole } from './types';
import { API_BASE_URL } from './constants';

export class UserService {
  async getUser(id: string): Promise<User> {
    const response = await fetch(`${API_BASE_URL}/users/${id}`);
    return response.json();
  }

  async updateUser(id: string, updates: Partial<User>): Promise<User> {
    const response = await fetch(`${API_BASE_URL}/users/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(updates),
      headers: { 'Content-Type': 'application/json' }
    });
    return response.json();
  }
}

// index.ts - barrel export
export * from './types';
export * from './userService';
export { API_BASE_URL } from './constants';
```

### 2. Enums vs Union Types
```typescript
// Use const enum for compile-time constants
const enum Direction {
  Up = 'UP',
  Down = 'DOWN',
  Left = 'LEFT',
  Right = 'RIGHT'
}

// Prefer union types for most cases (tree-shakeable)
type Direction = 'UP' | 'DOWN' | 'LEFT' | 'RIGHT';

// Use const assertion for readonly objects
const COLORS = {
  PRIMARY: '#007bff',
  SECONDARY: '#6c757d',
  SUCCESS: '#28a745'
} as const;

type ColorKey = keyof typeof COLORS;
type ColorValue = typeof COLORS[ColorKey];
```

## Async/Await and Promises

### 1. Proper Error Handling
```typescript
// Good - typed error handling
async function fetchUser(id: string): Promise<User> {
  try {
    const response = await fetch(`/api/users/${id}`);

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    const data = await response.json();
    return data;
  } catch (error) {
    if (error instanceof Error) {
      console.error('Error fetching user:', error.message);
    }
    throw error;
  }
}

// Type guard for unknown errors
function isErrorWithMessage(error: unknown): error is { message: string } {
  return (
    typeof error === 'object' &&
    error !== null &&
    'message' in error &&
    typeof (error as { message: unknown }).message === 'string'
  );
}
```

### 2. Promise Utilities
```typescript
// Promise.all for parallel execution
async function fetchMultipleUsers(ids: string[]): Promise<User[]> {
  const promises = ids.map(id => fetchUser(id));
  return Promise.all(promises);
}

// Promise.allSettled for handling partial failures
async function fetchUsersWithFallback(
  ids: string[]
): Promise<Array<User | null>> {
  const promises = ids.map(id => fetchUser(id));
  const results = await Promise.allSettled(promises);

  return results.map(result =>
    result.status === 'fulfilled' ? result.value : null
  );
}
```

## Null Safety

### 1. Strict Null Checks
```typescript
// Good - handle null/undefined explicitly
function greetUser(user: User | null): string {
  if (user === null) {
    return 'Hello, Guest!';
  }
  return `Hello, ${user.name}!`;
}

// Optional chaining
const userName = user?.profile?.name ?? 'Anonymous';

// Nullish coalescing
const port = config.port ?? 3000;

// Non-null assertion (use sparingly!)
const element = document.getElementById('root')!;
```

### 2. Type Guards
```typescript
// User-defined type guards
function isUser(obj: unknown): obj is User {
  return (
    typeof obj === 'object' &&
    obj !== null &&
    'id' in obj &&
    'name' in obj &&
    'email' in obj
  );
}

// Using type guards
function processData(data: unknown) {
  if (isUser(data)) {
    // TypeScript knows data is User here
    console.log(data.email);
  }
}

// Array type guard
function isStringArray(arr: unknown): arr is string[] {
  return Array.isArray(arr) && arr.every(item => typeof item === 'string');
}
```

## Classes and OOP

### 1. Class Design
```typescript
// Good class design with access modifiers
class UserManager {
  private users: Map<string, User> = new Map();
  private readonly maxUsers: number;

  constructor(maxUsers: number = 1000) {
    this.maxUsers = maxUsers;
  }

  public addUser(user: User): void {
    if (this.users.size >= this.maxUsers) {
      throw new Error('Maximum user limit reached');
    }
    this.users.set(user.id, user);
  }

  public getUser(id: string): User | undefined {
    return this.users.get(id);
  }

  public get userCount(): number {
    return this.users.size;
  }
}

// Abstract classes
abstract class BaseRepository<T extends { id: string }> {
  protected items: Map<string, T> = new Map();

  abstract validate(item: T): boolean;

  add(item: T): void {
    if (!this.validate(item)) {
      throw new Error('Invalid item');
    }
    this.items.set(item.id, item);
  }

  get(id: string): T | undefined {
    return this.items.get(id);
  }
}

class UserRepository extends BaseRepository<User> {
  validate(user: User): boolean {
    return user.email.includes('@');
  }
}
```

### 2. Interfaces and Implementation
```typescript
interface Logger {
  info(message: string): void;
  error(message: string, error?: Error): void;
  warn(message: string): void;
}

class ConsoleLogger implements Logger {
  info(message: string): void {
    console.log(`[INFO] ${message}`);
  }

  error(message: string, error?: Error): void {
    console.error(`[ERROR] ${message}`, error);
  }

  warn(message: string): void {
    console.warn(`[WARN] ${message}`);
  }
}

// Dependency injection
class UserService {
  constructor(private logger: Logger) {}

  async createUser(data: Partial<User>): Promise<User> {
    this.logger.info('Creating user');
    try {
      // Create user logic
      const user = await this.saveUser(data);
      this.logger.info(`User created: ${user.id}`);
      return user;
    } catch (error) {
      this.logger.error('Failed to create user', error as Error);
      throw error;
    }
  }

  private async saveUser(data: Partial<User>): Promise<User> {
    // Implementation
    throw new Error('Not implemented');
  }
}
```

## Functional Programming Patterns

### 1. Immutability
```typescript
// Readonly arrays and objects
function processUsers(users: readonly User[]): User[] {
  // users.push() // Error - readonly
  return users.map(user => ({ ...user, processed: true }));
}

// Deep readonly
type DeepReadonly<T> = {
  readonly [P in keyof T]: T[P] extends object ? DeepReadonly<T[P]> : T[P];
};

const config: DeepReadonly<AppConfig> = {
  api: { url: 'http://localhost', timeout: 5000 },
  features: { darkMode: true }
};
// config.api.timeout = 3000; // Error
```

### 2. Higher-Order Functions
```typescript
// Function that returns a function
function createMultiplier(factor: number): (n: number) => number {
  return (n: number) => n * factor;
}

const double = createMultiplier(2);
const triple = createMultiplier(3);

// Function composition
type Fn<T, R> = (arg: T) => R;

function compose<A, B, C>(f: Fn<B, C>, g: Fn<A, B>): Fn<A, C> {
  return (arg: A) => f(g(arg));
}

const addOne = (n: number) => n + 1;
const multiplyByTwo = (n: number) => n * 2;
const addOneThenDouble = compose(multiplyByTwo, addOne);
```

## Testing with TypeScript

### 1. Unit Testing
```typescript
// user.test.ts
import { describe, it, expect, beforeEach } from 'vitest';
import { UserManager } from './UserManager';
import { User } from './types';

describe('UserManager', () => {
  let userManager: UserManager;
  let mockUser: User;

  beforeEach(() => {
    userManager = new UserManager();
    mockUser = {
      id: '1',
      name: 'Test User',
      email: 'test@example.com',
      createdAt: new Date()
    };
  });

  it('should add a user', () => {
    userManager.addUser(mockUser);
    expect(userManager.getUser(mockUser.id)).toEqual(mockUser);
  });

  it('should return undefined for non-existent user', () => {
    expect(userManager.getUser('non-existent')).toBeUndefined();
  });

  it('should throw error when max users exceeded', () => {
    const smallManager = new UserManager(1);
    smallManager.addUser(mockUser);

    expect(() => {
      smallManager.addUser({ ...mockUser, id: '2' });
    }).toThrow('Maximum user limit reached');
  });
});
```

### 2. Mocking
```typescript
// Mocking with vitest
import { vi } from 'vitest';

interface EmailService {
  send(to: string, subject: string, body: string): Promise<void>;
}

const mockEmailService: EmailService = {
  send: vi.fn().mockResolvedValue(undefined)
};

// Usage in tests
it('should send welcome email', async () => {
  const service = new UserService(mockEmailService);
  await service.sendWelcomeEmail('user@example.com');

  expect(mockEmailService.send).toHaveBeenCalledWith(
    'user@example.com',
    'Welcome!',
    expect.any(String)
  );
});
```

## Performance Best Practices

### 1. Avoid Expensive Operations
```typescript
// Bad - creates new object on every access
class BadCounter {
  private count = 0;

  get data() {
    return { count: this.count, timestamp: Date.now() };
  }
}

// Good - memoize if needed
class GoodCounter {
  private count = 0;
  private cachedData: { count: number; timestamp: number } | null = null;

  get data() {
    if (this.cachedData === null || this.cachedData.count !== this.count) {
      this.cachedData = { count: this.count, timestamp: Date.now() };
    }
    return this.cachedData;
  }
}
```

### 2. Use Const Assertions
```typescript
// Without const assertion
const routes = {
  home: '/',
  about: '/about'
};
// Type: { home: string; about: string; }

// With const assertion
const routes = {
  home: '/',
  about: '/about'
} as const;
// Type: { readonly home: "/"; readonly about: "/about"; }
```

## Error Handling Patterns

### 1. Custom Error Classes
```typescript
class AppError extends Error {
  constructor(
    message: string,
    public code: string,
    public statusCode: number = 500
  ) {
    super(message);
    this.name = 'AppError';
    Object.setPrototypeOf(this, AppError.prototype);
  }
}

class ValidationError extends AppError {
  constructor(message: string, public fields: string[]) {
    super(message, 'VALIDATION_ERROR', 400);
    this.name = 'ValidationError';
  }
}

class NotFoundError extends AppError {
  constructor(resource: string, id: string) {
    super(`${resource} with id ${id} not found`, 'NOT_FOUND', 404);
    this.name = 'NotFoundError';
  }
}
```

### 2. Result Type Pattern
```typescript
type Success<T> = { ok: true; value: T };
type Failure<E> = { ok: false; error: E };
type Result<T, E = Error> = Success<T> | Failure<E>;

function divide(a: number, b: number): Result<number, string> {
  if (b === 0) {
    return { ok: false, error: 'Division by zero' };
  }
  return { ok: true, value: a / b };
}

// Usage
const result = divide(10, 2);
if (result.ok) {
  console.log(result.value);
} else {
  console.error(result.error);
}
```

## Common Pitfalls to Avoid

### 1. Type Assertions
```typescript
// Bad - unsafe type assertion
const user = data as User;

// Good - validate first
function parseUser(data: unknown): User {
  if (!isUser(data)) {
    throw new Error('Invalid user data');
  }
  return data;
}
```

### 2. Any Type
```typescript
// Bad - defeats TypeScript's purpose
function processData(data: any) {
  return data.value;
}

// Good - use unknown and validate
function processData(data: unknown) {
  if (typeof data === 'object' && data !== null && 'value' in data) {
    return (data as { value: unknown }).value;
  }
  throw new Error('Invalid data');
}
```

### 3. Non-null Assertions
```typescript
// Bad - can cause runtime errors
const element = document.getElementById('root')!;
element.innerHTML = 'Hello';

// Good - handle null case
const element = document.getElementById('root');
if (element) {
  element.innerHTML = 'Hello';
}
```

## Tools & Configuration

### Essential Tools
- **ESLint**: Linting with TypeScript support
- **Prettier**: Code formatting
- **ts-node**: Execute TypeScript directly
- **tsx**: Enhanced ts-node alternative
- **vitest** or **jest**: Testing framework
- **tsc**: TypeScript compiler
- **tsc-watch**: Watch mode compilation

### ESLint Configuration
```json
{
  "extends": [
    "eslint:recommended",
    "plugin:@typescript-eslint/recommended",
    "plugin:@typescript-eslint/recommended-requiring-type-checking",
    "prettier"
  ],
  "parser": "@typescript-eslint/parser",
  "parserOptions": {
    "project": "./tsconfig.json"
  },
  "plugins": ["@typescript-eslint"],
  "rules": {
    "@typescript-eslint/no-explicit-any": "error",
    "@typescript-eslint/explicit-function-return-type": "warn",
    "@typescript-eslint/no-unused-vars": "error",
    "@typescript-eslint/strict-boolean-expressions": "error"
  }
}
```

## Summary Checklist

- [ ] Enable strict mode in tsconfig.json
- [ ] Use explicit return types for functions
- [ ] Prefer interfaces for object shapes, types for unions
- [ ] Leverage utility types (Pick, Omit, Partial, etc.)
- [ ] Use generics for reusable type-safe code
- [ ] Handle null/undefined explicitly
- [ ] Create custom type guards for validation
- [ ] Use readonly for immutability
- [ ] Avoid `any`, prefer `unknown` with validation
- [ ] Implement proper error handling with typed errors
- [ ] Write unit tests with proper typing
- [ ] Use const assertions for literal types
- [ ] Configure ESLint with TypeScript rules
- [ ] Use access modifiers (private, protected, public)
- [ ] Leverage discriminated unions for complex state
- [ ] Avoid non-null assertions (!) when possible
- [ ] Use optional chaining (?.) and nullish coalescing (??)
