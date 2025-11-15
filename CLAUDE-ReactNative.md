# React Native Best Practices - CLAUDE Guide

## Modern React Native with TypeScript

### Component Structure
```typescript
// components/UserProfile.tsx
import React, { useState, useEffect, useCallback } from 'react';
import {
  View,
  Text,
  Image,
  StyleSheet,
  ActivityIndicator,
  TouchableOpacity,
  ScrollView
} from 'react-native';

interface User {
  id: string;
  name: string;
  email: string;
  avatar?: string;
}

interface UserProfileProps {
  userId: string;
  onUpdate?: (user: User) => void;
}

export function UserProfile({ userId, onUpdate }: UserProfileProps) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchUser() {
      setLoading(true);
      setError(null);

      try {
        const response = await fetch(`/api/users/${userId}`);
        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }
        const data = await response.json();

        if (!cancelled) {
          setUser(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Unknown error');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchUser();

    return () => {
      cancelled = true;
    };
  }, [userId]);

  const handleUpdate = useCallback(() => {
    if (user && onUpdate) {
      onUpdate(user);
    }
  }, [user, onUpdate]);

  if (loading) {
    return (
      <View style={styles.centered}>
        <ActivityIndicator size="large" color="#007AFF" />
      </View>
    );
  }

  if (error) {
    return (
      <View style={styles.centered}>
        <Text style={styles.errorText}>Error: {error}</Text>
      </View>
    );
  }

  if (!user) {
    return (
      <View style={styles.centered}>
        <Text>No user found</Text>
      </View>
    );
  }

  return (
    <ScrollView style={styles.container}>
      <View style={styles.card}>
        {user.avatar && (
          <Image
            source={{ uri: user.avatar }}
            style={styles.avatar}
            resizeMode="cover"
          />
        )}
        <Text style={styles.name}>{user.name}</Text>
        <Text style={styles.email}>{user.email}</Text>
        <TouchableOpacity
          style={styles.button}
          onPress={handleUpdate}
          activeOpacity={0.7}
        >
          <Text style={styles.buttonText}>Update User</Text>
        </TouchableOpacity>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#f5f5f5'
  },
  centered: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center'
  },
  card: {
    backgroundColor: 'white',
    margin: 16,
    padding: 20,
    borderRadius: 12,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 3
  },
  avatar: {
    width: 100,
    height: 100,
    borderRadius: 50,
    alignSelf: 'center',
    marginBottom: 16
  },
  name: {
    fontSize: 24,
    fontWeight: 'bold',
    textAlign: 'center',
    marginBottom: 8
  },
  email: {
    fontSize: 16,
    color: '#666',
    textAlign: 'center',
    marginBottom: 16
  },
  button: {
    backgroundColor: '#007AFF',
    paddingVertical: 12,
    paddingHorizontal: 24,
    borderRadius: 8,
    alignItems: 'center'
  },
  buttonText: {
    color: 'white',
    fontSize: 16,
    fontWeight: '600'
  },
  errorText: {
    color: '#FF3B30',
    fontSize: 16
  }
});
```

## Navigation with React Navigation

### 1. Stack Navigator Setup
```typescript
// navigation/AppNavigator.tsx
import { NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';

// Define navigation types
export type RootStackParamList = {
  Home: undefined;
  UserList: undefined;
  UserDetail: { userId: string; userName?: string };
  Settings: undefined;
};

export type HomeScreenProps = NativeStackScreenProps<RootStackParamList, 'Home'>;
export type UserDetailScreenProps = NativeStackScreenProps<RootStackParamList, 'UserDetail'>;

const Stack = createNativeStackNavigator<RootStackParamList>();

export function AppNavigator() {
  return (
    <NavigationContainer>
      <Stack.Navigator
        initialRouteName="Home"
        screenOptions={{
          headerStyle: {
            backgroundColor: '#007AFF'
          },
          headerTintColor: '#fff',
          headerTitleStyle: {
            fontWeight: 'bold'
          }
        }}
      >
        <Stack.Screen
          name="Home"
          component={HomeScreen}
          options={{ title: 'Home' }}
        />
        <Stack.Screen
          name="UserList"
          component={UserListScreen}
          options={{ title: 'Users' }}
        />
        <Stack.Screen
          name="UserDetail"
          component={UserDetailScreen}
          options={({ route }) => ({
            title: route.params.userName || 'User Details'
          })}
        />
        <Stack.Screen
          name="Settings"
          component={SettingsScreen}
          options={{
            presentation: 'modal',
            title: 'Settings'
          }}
        />
      </Stack.Navigator>
    </NavigationContainer>
  );
}

// Usage in screen
import { useNavigation } from '@react-navigation/native';
import type { NativeStackNavigationProp } from '@react-navigation/native-stack';

type NavigationProp = NativeStackNavigationProp<RootStackParamList>;

function UserListScreen() {
  const navigation = useNavigation<NavigationProp>();

  function handleUserPress(userId: string, userName: string) {
    navigation.navigate('UserDetail', { userId, userName });
  }

  function goToSettings() {
    navigation.navigate('Settings');
  }

  return (
    <View>
      {/* Your UI */}
    </View>
  );
}
```

### 2. Tab Navigator
```typescript
// navigation/TabNavigator.tsx
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { Ionicons } from '@expo/vector-icons';

type TabParamList = {
  HomeTab: undefined;
  Search: undefined;
  Profile: undefined;
};

const Tab = createBottomTabNavigator<TabParamList>();

export function TabNavigator() {
  return (
    <Tab.Navigator
      screenOptions={({ route }) => ({
        tabBarIcon: ({ focused, color, size }) => {
          let iconName: keyof typeof Ionicons.glyphMap;

          if (route.name === 'HomeTab') {
            iconName = focused ? 'home' : 'home-outline';
          } else if (route.name === 'Search') {
            iconName = focused ? 'search' : 'search-outline';
          } else if (route.name === 'Profile') {
            iconName = focused ? 'person' : 'person-outline';
          } else {
            iconName = 'help-outline';
          }

          return <Ionicons name={iconName} size={size} color={color} />;
        },
        tabBarActiveTintColor: '#007AFF',
        tabBarInactiveTintColor: 'gray',
        headerShown: false
      })}
    >
      <Tab.Screen name="HomeTab" component={HomeStack} options={{ title: 'Home' }} />
      <Tab.Screen name="Search" component={SearchScreen} />
      <Tab.Screen name="Profile" component={ProfileScreen} />
    </Tab.Navigator>
  );
}
```

## State Management

### 1. Zustand for React Native
```typescript
// stores/userStore.ts
import { create } from 'zustand';
import { persist, createJSONStorage } from 'zustand/middleware';
import AsyncStorage from '@react-native-async-storage/async-storage';

interface User {
  id: string;
  name: string;
  email: string;
}

interface UserState {
  user: User | null;
  users: User[];
  loading: boolean;
  error: string | null;
  setUser: (user: User | null) => void;
  fetchUsers: () => Promise<void>;
  logout: () => void;
}

export const useUserStore = create<UserState>()(
  persist(
    (set) => ({
      user: null,
      users: [],
      loading: false,
      error: null,

      setUser: (user) => set({ user }),

      fetchUsers: async () => {
        set({ loading: true, error: null });
        try {
          const response = await fetch('/api/users');
          if (!response.ok) throw new Error('Failed to fetch users');
          const users = await response.json();
          set({ users, loading: false });
        } catch (error) {
          set({
            error: error instanceof Error ? error.message : 'Unknown error',
            loading: false
          });
        }
      },

      logout: () => set({ user: null })
    }),
    {
      name: 'user-storage',
      storage: createJSONStorage(() => AsyncStorage)
    }
  )
);
```

### 2. Context API
```typescript
// contexts/ThemeContext.tsx
import React, { createContext, useContext, useState, ReactNode } from 'react';

type Theme = 'light' | 'dark';

interface ThemeContextType {
  theme: Theme;
  colors: {
    background: string;
    text: string;
    primary: string;
    secondary: string;
  };
  toggleTheme: () => void;
}

const ThemeContext = createContext<ThemeContextType | undefined>(undefined);

const themes = {
  light: {
    background: '#FFFFFF',
    text: '#000000',
    primary: '#007AFF',
    secondary: '#5856D6'
  },
  dark: {
    background: '#000000',
    text: '#FFFFFF',
    primary: '#0A84FF',
    secondary: '#5E5CE6'
  }
};

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>('light');

  const toggleTheme = () => {
    setTheme(prev => prev === 'light' ? 'dark' : 'light');
  };

  return (
    <ThemeContext.Provider
      value={{
        theme,
        colors: themes[theme],
        toggleTheme
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const context = useContext(ThemeContext);
  if (!context) {
    throw new Error('useTheme must be used within ThemeProvider');
  }
  return context;
}
```

## Custom Hooks

### 1. Platform-Specific Logic
```typescript
// hooks/usePlatform.ts
import { Platform } from 'react-native';

export function usePlatform() {
  const isIOS = Platform.OS === 'ios';
  const isAndroid = Platform.OS === 'android';
  const isWeb = Platform.OS === 'web';

  return {
    isIOS,
    isAndroid,
    isWeb,
    select: Platform.select,
    version: Platform.Version
  };
}

// Usage
function MyComponent() {
  const { isIOS, isAndroid } = usePlatform();

  return (
    <View style={isIOS ? styles.ios : styles.android}>
      <Text>Platform specific UI</Text>
    </View>
  );
}
```

### 2. Keyboard Handling
```typescript
// hooks/useKeyboard.ts
import { useEffect, useState } from 'react';
import { Keyboard, KeyboardEvent } from 'react-native';

export function useKeyboard() {
  const [isKeyboardVisible, setKeyboardVisible] = useState(false);
  const [keyboardHeight, setKeyboardHeight] = useState(0);

  useEffect(() => {
    const showSubscription = Keyboard.addListener(
      'keyboardDidShow',
      (e: KeyboardEvent) => {
        setKeyboardVisible(true);
        setKeyboardHeight(e.endCoordinates.height);
      }
    );

    const hideSubscription = Keyboard.addListener(
      'keyboardDidHide',
      () => {
        setKeyboardVisible(false);
        setKeyboardHeight(0);
      }
    );

    return () => {
      showSubscription.remove();
      hideSubscription.remove();
    };
  }, []);

  return {
    isKeyboardVisible,
    keyboardHeight,
    dismiss: Keyboard.dismiss
  };
}
```

### 3. Dimensions and Orientation
```typescript
// hooks/useDimensions.ts
import { useState, useEffect } from 'react';
import { Dimensions, ScaledSize } from 'react-native';

export function useDimensions() {
  const [dimensions, setDimensions] = useState(() => ({
    window: Dimensions.get('window'),
    screen: Dimensions.get('screen')
  }));

  useEffect(() => {
    const subscription = Dimensions.addEventListener(
      'change',
      ({ window, screen }) => {
        setDimensions({ window, screen });
      }
    );

    return () => subscription?.remove();
  }, []);

  const isPortrait = dimensions.window.height > dimensions.window.width;
  const isLandscape = !isPortrait;

  return {
    ...dimensions,
    isPortrait,
    isLandscape
  };
}
```

## Styling Best Practices

### 1. StyleSheet Organization
```typescript
import { StyleSheet, ViewStyle, TextStyle } from 'react-native';

// Define style types
interface Styles {
  container: ViewStyle;
  title: TextStyle;
  subtitle: TextStyle;
  button: ViewStyle;
  buttonText: TextStyle;
}

// Create reusable theme
const theme = {
  colors: {
    primary: '#007AFF',
    secondary: '#5856D6',
    success: '#34C759',
    danger: '#FF3B30',
    warning: '#FF9500',
    info: '#5AC8FA',
    light: '#F2F2F7',
    dark: '#1C1C1E',
    white: '#FFFFFF',
    black: '#000000'
  },
  spacing: {
    xs: 4,
    sm: 8,
    md: 16,
    lg: 24,
    xl: 32
  },
  borderRadius: {
    sm: 4,
    md: 8,
    lg: 12,
    xl: 16,
    full: 9999
  },
  fontSize: {
    xs: 12,
    sm: 14,
    md: 16,
    lg: 18,
    xl: 24,
    xxl: 32
  }
};

const styles = StyleSheet.create<Styles>({
  container: {
    flex: 1,
    backgroundColor: theme.colors.white,
    padding: theme.spacing.md
  },
  title: {
    fontSize: theme.fontSize.xl,
    fontWeight: 'bold',
    color: theme.colors.dark,
    marginBottom: theme.spacing.sm
  },
  subtitle: {
    fontSize: theme.fontSize.md,
    color: theme.colors.dark,
    opacity: 0.6
  },
  button: {
    backgroundColor: theme.colors.primary,
    paddingVertical: theme.spacing.sm,
    paddingHorizontal: theme.spacing.md,
    borderRadius: theme.borderRadius.md,
    alignItems: 'center'
  },
  buttonText: {
    color: theme.colors.white,
    fontSize: theme.fontSize.md,
    fontWeight: '600'
  }
});

export { styles, theme };
```

### 2. Responsive Styles
```typescript
import { StyleSheet, Dimensions } from 'react-native';

const { width, height } = Dimensions.get('window');

// Responsive functions
export const wp = (percentage: number) => {
  return (percentage * width) / 100;
};

export const hp = (percentage: number) => {
  return (percentage * height) / 100;
};

// Scale factor based on iPhone 11 Pro
const baseWidth = 375;
export const scale = (size: number) => {
  return (width / baseWidth) * size;
};

// Usage
const styles = StyleSheet.create({
  container: {
    width: wp(90),
    height: hp(50),
    padding: scale(16)
  },
  title: {
    fontSize: scale(24)
  }
});
```

## Performance Optimization

### 1. FlatList Best Practices
```typescript
import { FlatList, View, Text } from 'react-native';
import { memo } from 'react';

interface User {
  id: string;
  name: string;
  email: string;
}

// Memoize list item component
const UserItem = memo(({ user }: { user: User }) => {
  return (
    <View style={styles.item}>
      <Text style={styles.name}>{user.name}</Text>
      <Text style={styles.email}>{user.email}</Text>
    </View>
  );
});

function UserList({ users }: { users: User[] }) {
  const renderItem = ({ item }: { item: User }) => <UserItem user={item} />;

  const keyExtractor = (item: User) => item.id;

  const getItemLayout = (data: User[] | null | undefined, index: number) => ({
    length: ITEM_HEIGHT,
    offset: ITEM_HEIGHT * index,
    index
  });

  return (
    <FlatList
      data={users}
      renderItem={renderItem}
      keyExtractor={keyExtractor}
      getItemLayout={getItemLayout}
      initialNumToRender={10}
      maxToRenderPerBatch={10}
      windowSize={5}
      removeClippedSubviews={true}
      updateCellsBatchingPeriod={50}
    />
  );
}

const ITEM_HEIGHT = 80;
```

### 2. Image Optimization
```typescript
import { Image } from 'react-native';
import FastImage from 'react-native-fast-image';

// Use FastImage for better performance
function OptimizedImage({ uri }: { uri: string }) {
  return (
    <FastImage
      style={styles.image}
      source={{
        uri,
        priority: FastImage.priority.high,
        cache: FastImage.cacheControl.immutable
      }}
      resizeMode={FastImage.resizeMode.cover}
    />
  );
}

// Preload images
FastImage.preload([
  { uri: 'https://example.com/image1.jpg' },
  { uri: 'https://example.com/image2.jpg' }
]);
```

### 3. Reanimated for Smooth Animations
```typescript
import Animated, {
  useAnimatedStyle,
  useSharedValue,
  withSpring,
  withTiming
} from 'react-native-reanimated';
import { TouchableOpacity } from 'react-native';

function AnimatedButton() {
  const scale = useSharedValue(1);

  const animatedStyle = useAnimatedStyle(() => ({
    transform: [{ scale: scale.value }]
  }));

  const handlePressIn = () => {
    scale.value = withSpring(0.95);
  };

  const handlePressOut = () => {
    scale.value = withSpring(1);
  };

  return (
    <TouchableOpacity
      onPressIn={handlePressIn}
      onPressOut={handlePressOut}
      activeOpacity={1}
    >
      <Animated.View style={[styles.button, animatedStyle]}>
        <Text style={styles.buttonText}>Press Me</Text>
      </Animated.View>
    </TouchableOpacity>
  );
}
```

## Forms and Input Handling

### 1. Controlled Inputs
```typescript
import { useState } from 'react';
import {
  View,
  TextInput,
  Text,
  TouchableOpacity,
  KeyboardAvoidingView,
  Platform,
  ScrollView
} from 'react-native';

interface FormData {
  name: string;
  email: string;
  password: string;
}

function LoginForm() {
  const [formData, setFormData] = useState<FormData>({
    name: '',
    email: '',
    password: ''
  });
  const [errors, setErrors] = useState<Partial<FormData>>({});

  const handleChange = (field: keyof FormData) => (value: string) => {
    setFormData(prev => ({ ...prev, [field]: value }));
    if (errors[field]) {
      setErrors(prev => ({ ...prev, [field]: undefined }));
    }
  };

  const validate = (): boolean => {
    const newErrors: Partial<FormData> = {};

    if (!formData.name.trim()) {
      newErrors.name = 'Name is required';
    }

    if (!formData.email.includes('@')) {
      newErrors.email = 'Invalid email';
    }

    if (formData.password.length < 8) {
      newErrors.password = 'Password must be at least 8 characters';
    }

    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleSubmit = () => {
    if (validate()) {
      console.log('Form submitted:', formData);
    }
  };

  return (
    <KeyboardAvoidingView
      behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
      style={styles.container}
    >
      <ScrollView keyboardShouldPersistTaps="handled">
        <View style={styles.form}>
          <View style={styles.inputGroup}>
            <Text style={styles.label}>Name</Text>
            <TextInput
              style={styles.input}
              value={formData.name}
              onChangeText={handleChange('name')}
              placeholder="Enter your name"
              autoCapitalize="words"
            />
            {errors.name && <Text style={styles.error}>{errors.name}</Text>}
          </View>

          <View style={styles.inputGroup}>
            <Text style={styles.label}>Email</Text>
            <TextInput
              style={styles.input}
              value={formData.email}
              onChangeText={handleChange('email')}
              placeholder="Enter your email"
              keyboardType="email-address"
              autoCapitalize="none"
            />
            {errors.email && <Text style={styles.error}>{errors.email}</Text>}
          </View>

          <View style={styles.inputGroup}>
            <Text style={styles.label}>Password</Text>
            <TextInput
              style={styles.input}
              value={formData.password}
              onChangeText={handleChange('password')}
              placeholder="Enter your password"
              secureTextEntry
              autoCapitalize="none"
            />
            {errors.password && <Text style={styles.error}>{errors.password}</Text>}
          </View>

          <TouchableOpacity style={styles.button} onPress={handleSubmit}>
            <Text style={styles.buttonText}>Submit</Text>
          </TouchableOpacity>
        </View>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}
```

## Testing

### 1. Component Testing with React Native Testing Library
```typescript
// UserCard.test.tsx
import { render, fireEvent } from '@testing-library/react-native';
import { UserCard } from './UserCard';

describe('UserCard', () => {
  const mockUser = {
    id: '1',
    name: 'John Doe',
    email: 'john@example.com'
  };

  it('renders user information', () => {
    const { getByText } = render(
      <UserCard user={mockUser} onPress={() => {}} />
    );

    expect(getByText('John Doe')).toBeTruthy();
    expect(getByText('john@example.com')).toBeTruthy();
  });

  it('calls onPress when pressed', () => {
    const onPress = jest.fn();
    const { getByTestId } = render(
      <UserCard user={mockUser} onPress={onPress} />
    );

    fireEvent.press(getByTestId('user-card'));

    expect(onPress).toHaveBeenCalledWith(mockUser.id);
  });
});
```

## Platform-Specific Code

### 1. Platform-Specific Files
```typescript
// Button.ios.tsx
export function Button({ title, onPress }: ButtonProps) {
  return (
    <TouchableOpacity style={styles.iosButton} onPress={onPress}>
      <Text style={styles.iosButtonText}>{title}</Text>
    </TouchableOpacity>
  );
}

// Button.android.tsx
export function Button({ title, onPress }: ButtonProps) {
  return (
    <TouchableOpacity style={styles.androidButton} onPress={onPress}>
      <Text style={styles.androidButtonText}>{title}</Text>
    </TouchableOpacity>
  );
}

// Import will automatically select the right file
import { Button } from './Button';
```

### 2. Platform Select
```typescript
import { Platform, StyleSheet } from 'react-native';

const styles = StyleSheet.create({
  container: {
    padding: Platform.select({
      ios: 16,
      android: 12,
      default: 14
    })
  },
  text: {
    fontSize: Platform.OS === 'ios' ? 16 : 14,
    fontFamily: Platform.select({
      ios: 'System',
      android: 'Roboto',
      default: 'System'
    })
  }
});
```

## Native Modules and Permissions

### 1. Requesting Permissions
```typescript
import { useState, useEffect } from 'react';
import { Platform, PermissionsAndroid } from 'react-native';
import { Camera } from 'react-native-camera-kit';

export function useCamera() {
  const [hasPermission, setHasPermission] = useState(false);

  useEffect(() => {
    requestCameraPermission();
  }, []);

  async function requestCameraPermission() {
    if (Platform.OS === 'android') {
      try {
        const granted = await PermissionsAndroid.request(
          PermissionsAndroid.PERMISSIONS.CAMERA,
          {
            title: 'Camera Permission',
            message: 'App needs access to your camera',
            buttonNeutral: 'Ask Me Later',
            buttonNegative: 'Cancel',
            buttonPositive: 'OK'
          }
        );
        setHasPermission(granted === PermissionsAndroid.RESULTS.GRANTED);
      } catch (err) {
        console.warn(err);
      }
    } else {
      // iOS permission handled in Info.plist
      setHasPermission(true);
    }
  }

  return { hasPermission, requestCameraPermission };
}
```

## Common Pitfalls to Avoid

1. **Not using KeyboardAvoidingView** - Keyboard can cover inputs
2. **Forgetting platform differences** - iOS and Android behave differently
3. **Not optimizing FlatList** - Can cause performance issues
4. **Using ScrollView for long lists** - Use FlatList instead
5. **Not handling safe areas** - Use SafeAreaView
6. **Inline styles in render** - Use StyleSheet.create
7. **Not memoizing callbacks** - Causes unnecessary re-renders
8. **Not cleaning up listeners** - Memory leaks
9. **Hardcoding dimensions** - Use responsive utilities
10. **Not testing on both platforms** - Platform-specific bugs

## Debugging

### 1. React Native Debugger
```typescript
// Debug logging
if (__DEV__) {
  console.log('Development mode');
  console.tron.log('Using Reactotron');
}

// Performance monitoring
import { InteractionManager } from 'react-native';

InteractionManager.runAfterInteractions(() => {
  // Expensive task after animations complete
  console.log('Interactions complete');
});
```

### 2. Flipper Integration
```typescript
// Add Flipper plugins for network, layout, and database debugging
// Configure in android/app/src/debug/java/com/yourapp/ReactNativeFlipper.java
// and ios/Podfile
```

## Build and Deployment

### 1. Environment Variables
```typescript
// .env
API_URL=https://api.example.com
APP_NAME=MyApp

// app.config.ts or app.json
export default {
  name: process.env.APP_NAME,
  extra: {
    apiUrl: process.env.API_URL
  }
};

// Usage
import Constants from 'expo-constants';

const API_URL = Constants.expoConfig?.extra?.apiUrl;
```

### 2. Code Push for OTA Updates
```typescript
import codePush from 'react-native-code-push';

const codePushOptions = {
  checkFrequency: codePush.CheckFrequency.ON_APP_RESUME,
  installMode: codePush.InstallMode.ON_NEXT_RESUME
};

export default codePush(codePushOptions)(App);
```

## Summary Checklist

- [ ] Use TypeScript for type safety
- [ ] Implement proper navigation with React Navigation
- [ ] Use FlatList for long lists, not ScrollView
- [ ] Optimize images with FastImage
- [ ] Use Reanimated for smooth animations
- [ ] Handle keyboard with KeyboardAvoidingView
- [ ] Use SafeAreaView for safe area insets
- [ ] Implement proper error boundaries
- [ ] Use platform-specific code when needed
- [ ] Request and handle permissions properly
- [ ] Use StyleSheet.create for styles
- [ ] Implement responsive design with dimension utilities
- [ ] Test on both iOS and Android
- [ ] Use Zustand or Context for state management
- [ ] Memoize components and callbacks
- [ ] Clean up listeners and subscriptions
- [ ] Use proper loading and error states
- [ ] Implement proper form validation
- [ ] Use environment variables for configuration
- [ ] Set up proper debugging tools (Flipper, Reactotron)
