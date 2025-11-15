# Vue.js Best Practices - CLAUDE Guide

## Vue 3 Composition API (Recommended)

### Component Structure
```vue
<script setup lang="ts">
import { ref, computed, onMounted, watch } from 'vue';
import type { User } from '@/types';

// Props with TypeScript
interface Props {
  userId: string;
  initialData?: User;
}

const props = withDefaults(defineProps<Props>(), {
  initialData: undefined
});

// Emits
interface Emits {
  (e: 'update', user: User): void;
  (e: 'delete', id: string): void;
}

const emit = defineEmits<Emits>();

// Reactive state
const user = ref<User | null>(null);
const loading = ref(false);
const error = ref<string | null>(null);

// Computed properties
const displayName = computed(() => {
  return user.value ? `${user.value.firstName} ${user.value.lastName}` : 'Unknown';
});

const isValid = computed(() => {
  return user.value !== null && user.value.email.includes('@');
});

// Methods
async function fetchUser() {
  loading.value = true;
  error.value = null;

  try {
    const response = await fetch(`/api/users/${props.userId}`);
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    user.value = await response.json();
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'Unknown error';
  } finally {
    loading.value = false;
  }
}

function handleUpdate() {
  if (user.value) {
    emit('update', user.value);
  }
}

// Lifecycle hooks
onMounted(() => {
  if (props.initialData) {
    user.value = props.initialData;
  } else {
    fetchUser();
  }
});

// Watchers
watch(() => props.userId, (newId) => {
  if (newId) {
    fetchUser();
  }
});

watch(user, (newUser) => {
  if (newUser) {
    console.log('User updated:', newUser);
  }
}, { deep: true });
</script>

<template>
  <div class="user-card">
    <div v-if="loading" class="loading">Loading...</div>

    <div v-else-if="error" class="error">
      Error: {{ error }}
    </div>

    <div v-else-if="user" class="user-content">
      <h2>{{ displayName }}</h2>
      <p>Email: {{ user.email }}</p>
      <button @click="handleUpdate" :disabled="!isValid">
        Update User
      </button>
    </div>

    <div v-else class="no-data">
      No user data available
    </div>
  </div>
</template>

<style scoped>
.user-card {
  padding: 1rem;
  border: 1px solid #ddd;
  border-radius: 8px;
}

.loading,
.error,
.no-data {
  padding: 2rem;
  text-align: center;
}

.error {
  color: #d32f2f;
}

.user-content button {
  margin-top: 1rem;
  padding: 0.5rem 1rem;
  background-color: #42b983;
  color: white;
  border: none;
  border-radius: 4px;
  cursor: pointer;
}

.user-content button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
</style>
```

## Composables (Custom Hooks)

### 1. Reusable Logic with Composables
```typescript
// composables/useAsync.ts
import { ref, type Ref } from 'vue';

export interface UseAsyncReturn<T> {
  data: Ref<T | null>;
  error: Ref<Error | null>;
  loading: Ref<boolean>;
  execute: (...args: any[]) => Promise<void>;
}

export function useAsync<T>(
  asyncFunction: (...args: any[]) => Promise<T>
): UseAsyncReturn<T> {
  const data = ref<T | null>(null);
  const error = ref<Error | null>(null);
  const loading = ref(false);

  async function execute(...args: any[]) {
    loading.value = true;
    error.value = null;

    try {
      data.value = await asyncFunction(...args);
    } catch (e) {
      error.value = e instanceof Error ? e : new Error('Unknown error');
    } finally {
      loading.value = false;
    }
  }

  return { data, error, loading, execute };
}

// Usage in component
import { useAsync } from '@/composables/useAsync';

const { data: user, loading, error, execute: fetchUser } = useAsync(
  async (id: string) => {
    const response = await fetch(`/api/users/${id}`);
    return response.json();
  }
);

onMounted(() => {
  fetchUser(props.userId);
});
```

### 2. Common Composables
```typescript
// composables/useLocalStorage.ts
import { ref, watch, type Ref } from 'vue';

export function useLocalStorage<T>(
  key: string,
  defaultValue: T
): Ref<T> {
  const storedValue = localStorage.getItem(key);
  const data = ref<T>(
    storedValue ? JSON.parse(storedValue) : defaultValue
  ) as Ref<T>;

  watch(data, (newValue) => {
    localStorage.setItem(key, JSON.stringify(newValue));
  }, { deep: true });

  return data;
}

// composables/useDebounce.ts
import { ref, watch, type Ref } from 'vue';

export function useDebounce<T>(value: Ref<T>, delay: number = 300): Ref<T> {
  const debouncedValue = ref(value.value) as Ref<T>;
  let timeout: ReturnType<typeof setTimeout>;

  watch(value, (newValue) => {
    clearTimeout(timeout);
    timeout = setTimeout(() => {
      debouncedValue.value = newValue;
    }, delay);
  });

  return debouncedValue;
}

// composables/useFetch.ts
import { ref, type Ref } from 'vue';

export interface UseFetchOptions {
  immediate?: boolean;
}

export function useFetch<T>(url: string, options: UseFetchOptions = {}) {
  const data = ref<T | null>(null);
  const error = ref<Error | null>(null);
  const loading = ref(false);

  async function fetch() {
    loading.value = true;
    error.value = null;

    try {
      const response = await window.fetch(url);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      data.value = await response.json();
    } catch (e) {
      error.value = e instanceof Error ? e : new Error('Fetch failed');
    } finally {
      loading.value = false;
    }
  }

  if (options.immediate) {
    fetch();
  }

  return { data, error, loading, refetch: fetch };
}
```

## State Management with Pinia

### 1. Store Definition
```typescript
// stores/user.ts
import { defineStore } from 'pinia';
import { ref, computed } from 'vue';
import type { User } from '@/types';

export const useUserStore = defineStore('user', () => {
  // State
  const user = ref<User | null>(null);
  const users = ref<User[]>([]);
  const loading = ref(false);
  const error = ref<string | null>(null);

  // Getters
  const isAuthenticated = computed(() => user.value !== null);
  const fullName = computed(() => {
    return user.value
      ? `${user.value.firstName} ${user.value.lastName}`
      : '';
  });
  const userCount = computed(() => users.value.length);

  // Actions
  async function fetchUser(id: string) {
    loading.value = true;
    error.value = null;

    try {
      const response = await fetch(`/api/users/${id}`);
      if (!response.ok) {
        throw new Error('Failed to fetch user');
      }
      user.value = await response.json();
    } catch (e) {
      error.value = e instanceof Error ? e.message : 'Unknown error';
      throw e;
    } finally {
      loading.value = false;
    }
  }

  async function fetchUsers() {
    loading.value = true;
    error.value = null;

    try {
      const response = await fetch('/api/users');
      if (!response.ok) {
        throw new Error('Failed to fetch users');
      }
      users.value = await response.json();
    } catch (e) {
      error.value = e instanceof Error ? e.message : 'Unknown error';
      throw e;
    } finally {
      loading.value = false;
    }
  }

  async function updateUser(id: string, updates: Partial<User>) {
    loading.value = true;
    error.value = null;

    try {
      const response = await fetch(`/api/users/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updates)
      });

      if (!response.ok) {
        throw new Error('Failed to update user');
      }

      const updated = await response.json();
      user.value = updated;

      // Update in users array
      const index = users.value.findIndex(u => u.id === id);
      if (index !== -1) {
        users.value[index] = updated;
      }

      return updated;
    } catch (e) {
      error.value = e instanceof Error ? e.message : 'Unknown error';
      throw e;
    } finally {
      loading.value = false;
    }
  }

  function logout() {
    user.value = null;
  }

  function $reset() {
    user.value = null;
    users.value = [];
    loading.value = false;
    error.value = null;
  }

  return {
    // State
    user,
    users,
    loading,
    error,
    // Getters
    isAuthenticated,
    fullName,
    userCount,
    // Actions
    fetchUser,
    fetchUsers,
    updateUser,
    logout,
    $reset
  };
});

// Usage in component
import { useUserStore } from '@/stores/user';

const userStore = useUserStore();

onMounted(() => {
  userStore.fetchUsers();
});
```

### 2. Store Composition
```typescript
// stores/cart.ts
import { defineStore } from 'pinia';
import { computed, ref } from 'vue';
import { useUserStore } from './user';
import type { CartItem } from '@/types';

export const useCartStore = defineStore('cart', () => {
  const userStore = useUserStore();

  const items = ref<CartItem[]>([]);

  const total = computed(() => {
    return items.value.reduce((sum, item) => sum + item.price * item.quantity, 0);
  });

  const itemCount = computed(() => {
    return items.value.reduce((sum, item) => sum + item.quantity, 0);
  });

  function addItem(item: CartItem) {
    const existingItem = items.value.find(i => i.id === item.id);

    if (existingItem) {
      existingItem.quantity += item.quantity;
    } else {
      items.value.push({ ...item });
    }
  }

  function removeItem(id: string) {
    const index = items.value.findIndex(i => i.id === id);
    if (index !== -1) {
      items.value.splice(index, 1);
    }
  }

  async function checkout() {
    if (!userStore.isAuthenticated) {
      throw new Error('Must be logged in to checkout');
    }

    // Checkout logic
  }

  return {
    items,
    total,
    itemCount,
    addItem,
    removeItem,
    checkout
  };
});
```

## Router Best Practices

### 1. Router Configuration
```typescript
// router/index.ts
import { createRouter, createWebHistory } from 'vue-router';
import type { RouteRecordRaw } from 'vue-router';
import { useUserStore } from '@/stores/user';

const routes: RouteRecordRaw[] = [
  {
    path: '/',
    name: 'home',
    component: () => import('@/views/HomePage.vue')
  },
  {
    path: '/users',
    name: 'users',
    component: () => import('@/views/UsersPage.vue'),
    meta: { requiresAuth: true }
  },
  {
    path: '/users/:id',
    name: 'user-detail',
    component: () => import('@/views/UserDetail.vue'),
    props: true, // Pass route params as props
    meta: { requiresAuth: true }
  },
  {
    path: '/login',
    name: 'login',
    component: () => import('@/views/LoginPage.vue'),
    meta: { guest: true }
  },
  {
    path: '/:pathMatch(.*)*',
    name: 'not-found',
    component: () => import('@/views/NotFound.vue')
  }
];

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes
});

// Navigation guards
router.beforeEach((to, from, next) => {
  const userStore = useUserStore();

  if (to.meta.requiresAuth && !userStore.isAuthenticated) {
    next({ name: 'login', query: { redirect: to.fullPath } });
  } else if (to.meta.guest && userStore.isAuthenticated) {
    next({ name: 'home' });
  } else {
    next();
  }
});

export default router;
```

### 2. Programmatic Navigation
```vue
<script setup lang="ts">
import { useRouter, useRoute } from 'vue-router';

const router = useRouter();
const route = useRoute();

function goToUser(id: string) {
  router.push({ name: 'user-detail', params: { id } });
}

function goBack() {
  router.back();
}

// Access route params
const userId = computed(() => route.params.id as string);

// Access query params
const searchQuery = computed(() => route.query.search as string | undefined);
</script>
```

## Component Communication

### 1. Props and Emits
```vue
<!-- ParentComponent.vue -->
<script setup lang="ts">
import { ref } from 'vue';
import ChildComponent from './ChildComponent.vue';

const count = ref(0);

function handleIncrement(value: number) {
  count.value += value;
}
</script>

<template>
  <div>
    <p>Count: {{ count }}</p>
    <ChildComponent :initial-count="count" @increment="handleIncrement" />
  </div>
</template>

<!-- ChildComponent.vue -->
<script setup lang="ts">
interface Props {
  initialCount: number;
}

const props = defineProps<Props>();

interface Emits {
  (e: 'increment', value: number): void;
}

const emit = defineEmits<Emits>();

function handleClick() {
  emit('increment', 1);
}
</script>

<template>
  <div>
    <p>Initial: {{ initialCount }}</p>
    <button @click="handleClick">Increment</button>
  </div>
</template>
```

### 2. Provide/Inject
```vue
<!-- ParentComponent.vue -->
<script setup lang="ts">
import { provide, ref } from 'vue';
import type { InjectionKey, Ref } from 'vue';

export interface ThemeContext {
  theme: Ref<'light' | 'dark'>;
  toggleTheme: () => void;
}

export const ThemeKey: InjectionKey<ThemeContext> = Symbol('theme');

const theme = ref<'light' | 'dark'>('light');

function toggleTheme() {
  theme.value = theme.value === 'light' ? 'dark' : 'light';
}

provide(ThemeKey, {
  theme,
  toggleTheme
});
</script>

<!-- ChildComponent.vue (any level deep) -->
<script setup lang="ts">
import { inject } from 'vue';
import { ThemeKey } from './ParentComponent.vue';

const themeContext = inject(ThemeKey);

if (!themeContext) {
  throw new Error('ThemeContext not provided');
}

const { theme, toggleTheme } = themeContext;
</script>

<template>
  <div :class="theme">
    <p>Current theme: {{ theme }}</p>
    <button @click="toggleTheme">Toggle Theme</button>
  </div>
</template>
```

### 3. Template Refs
```vue
<script setup lang="ts">
import { ref, onMounted } from 'vue';

const inputRef = ref<HTMLInputElement | null>(null);
const childRef = ref<InstanceType<typeof ChildComponent> | null>(null);

onMounted(() => {
  // Focus input on mount
  inputRef.value?.focus();

  // Access child component methods
  childRef.value?.someMethod();
});

defineExpose({
  // Expose methods to parent
  focus: () => inputRef.value?.focus()
});
</script>

<template>
  <div>
    <input ref="inputRef" type="text" />
    <ChildComponent ref="childRef" />
  </div>
</template>
```

## Performance Optimization

### 1. Lazy Loading Components
```typescript
// Lazy load route components
const UserPage = () => import('@/views/UserPage.vue');

// Lazy load components with defineAsyncComponent
import { defineAsyncComponent } from 'vue';

const AsyncModal = defineAsyncComponent({
  loader: () => import('@/components/Modal.vue'),
  loadingComponent: LoadingSpinner,
  errorComponent: ErrorComponent,
  delay: 200,
  timeout: 3000
});
```

### 2. Computed vs Methods
```vue
<script setup lang="ts">
import { ref, computed } from 'vue';

const items = ref([1, 2, 3, 4, 5]);

// Good - cached, only recomputes when items changes
const total = computed(() => {
  console.log('Computing total');
  return items.value.reduce((sum, item) => sum + item, 0);
});

// Bad - recalculates on every render
function getTotal() {
  console.log('Computing total');
  return items.value.reduce((sum, item) => sum + item, 0);
}
</script>

<template>
  <div>
    <!-- Cached -->
    <p>Total: {{ total }}</p>
    <p>Total again: {{ total }}</p>

    <!-- Recalculated twice -->
    <p>Total: {{ getTotal() }}</p>
    <p>Total again: {{ getTotal() }}</p>
  </div>
</template>
```

### 3. v-memo and v-once
```vue
<template>
  <!-- Render once, never update -->
  <div v-once>
    <h1>{{ staticTitle }}</h1>
  </div>

  <!-- Only re-render when dependencies change -->
  <div v-memo="[item.id, item.selected]">
    <ItemCard :item="item" />
  </div>

  <!-- List rendering with v-memo -->
  <div
    v-for="item in list"
    :key="item.id"
    v-memo="[item.id === selected, item.name]"
  >
    {{ item.name }}
  </div>
</template>
```

### 4. Virtual Scrolling for Large Lists
```vue
<script setup lang="ts">
import { ref } from 'vue';
// Use vue-virtual-scroller or similar
import { RecycleScroller } from 'vue-virtual-scroller';
import 'vue-virtual-scroller/dist/vue-virtual-scroller.css';

const items = ref(Array.from({ length: 10000 }, (_, i) => ({
  id: i,
  name: `Item ${i}`
})));
</script>

<template>
  <RecycleScroller
    :items="items"
    :item-size="50"
    key-field="id"
    class="scroller"
  >
    <template #default="{ item }">
      <div class="item">{{ item.name }}</div>
    </template>
  </RecycleScroller>
</template>
```

## Testing

### 1. Component Testing with Vitest
```typescript
// UserCard.spec.ts
import { describe, it, expect, vi } from 'vitest';
import { mount } from '@vue/test-utils';
import UserCard from '@/components/UserCard.vue';

describe('UserCard', () => {
  it('renders user information', () => {
    const wrapper = mount(UserCard, {
      props: {
        user: {
          id: '1',
          name: 'John Doe',
          email: 'john@example.com'
        }
      }
    });

    expect(wrapper.text()).toContain('John Doe');
    expect(wrapper.text()).toContain('john@example.com');
  });

  it('emits delete event when button clicked', async () => {
    const wrapper = mount(UserCard, {
      props: {
        user: { id: '1', name: 'John Doe', email: 'john@example.com' }
      }
    });

    await wrapper.find('button.delete').trigger('click');

    expect(wrapper.emitted('delete')).toBeTruthy();
    expect(wrapper.emitted('delete')?.[0]).toEqual(['1']);
  });

  it('shows loading state', () => {
    const wrapper = mount(UserCard, {
      props: {
        loading: true,
        user: null
      }
    });

    expect(wrapper.find('.loading').exists()).toBe(true);
  });
});
```

### 2. Testing Composables
```typescript
// useCounter.spec.ts
import { describe, it, expect } from 'vitest';
import { useCounter } from '@/composables/useCounter';

describe('useCounter', () => {
  it('initializes with default value', () => {
    const { count } = useCounter();
    expect(count.value).toBe(0);
  });

  it('initializes with custom value', () => {
    const { count } = useCounter(10);
    expect(count.value).toBe(10);
  });

  it('increments count', () => {
    const { count, increment } = useCounter();
    increment();
    expect(count.value).toBe(1);
    increment();
    expect(count.value).toBe(2);
  });

  it('decrements count', () => {
    const { count, decrement } = useCounter(5);
    decrement();
    expect(count.value).toBe(4);
  });
});
```

### 3. Testing Pinia Stores
```typescript
// user.store.spec.ts
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { setActivePinia, createPinia } from 'pinia';
import { useUserStore } from '@/stores/user';

describe('User Store', () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
  });

  it('initializes with null user', () => {
    const store = useUserStore();
    expect(store.user).toBeNull();
    expect(store.isAuthenticated).toBe(false);
  });

  it('fetches user successfully', async () => {
    const store = useUserStore();

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ id: '1', name: 'John' })
    });

    await store.fetchUser('1');

    expect(store.user).toEqual({ id: '1', name: 'John' });
    expect(store.loading).toBe(false);
  });

  it('handles fetch error', async () => {
    const store = useUserStore();

    global.fetch = vi.fn().mockRejectedValue(new Error('Network error'));

    await expect(store.fetchUser('1')).rejects.toThrow();
    expect(store.error).toBeTruthy();
  });
});
```

## TypeScript Integration

### 1. Component Props TypeScript
```vue
<script setup lang="ts">
import type { PropType } from 'vue';

interface User {
  id: string;
  name: string;
  email: string;
}

interface Props {
  user: User;
  status?: 'active' | 'inactive';
  tags: string[];
  onClick?: (id: string) => void;
}

// Generic syntax (preferred in Vue 3.3+)
const props = withDefaults(defineProps<Props>(), {
  status: 'active',
  tags: () => []
});

// Alternative: PropType syntax
const props = defineProps({
  user: {
    type: Object as PropType<User>,
    required: true
  },
  status: {
    type: String as PropType<'active' | 'inactive'>,
    default: 'active'
  }
});
</script>
```

## Common Pitfalls to Avoid

1. **Mutating Props** - Props are readonly, emit events instead
2. **Not using key in v-for** - Always provide unique keys
3. **Overusing watchers** - Prefer computed properties
4. **Not cleaning up side effects** - Use onUnmounted to cleanup
5. **Accessing refs before mount** - Use onMounted hook
6. **Deeply nested reactive objects** - Can cause performance issues
7. **Using v-if with v-for** - Use computed to filter instead
8. **Not using TypeScript** - TypeScript catches many bugs early

## Summary Checklist

- [ ] Use Composition API with `<script setup>`
- [ ] Define props and emits with TypeScript
- [ ] Use composables for reusable logic
- [ ] Implement Pinia for state management
- [ ] Lazy load routes and heavy components
- [ ] Use computed for derived state
- [ ] Provide unique keys in v-for
- [ ] Use proper TypeScript types
- [ ] Write unit tests for components and composables
- [ ] Implement proper error handling
- [ ] Use virtual scrolling for large lists
- [ ] Leverage v-memo for performance
- [ ] Set up proper router guards
- [ ] Use provide/inject for deep prop drilling
- [ ] Clean up side effects in onUnmounted
- [ ] Configure ESLint and Prettier
- [ ] Use scoped styles
