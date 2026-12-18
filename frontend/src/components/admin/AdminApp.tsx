'use client';

import { Admin, Resource, Layout, AppBar, TitlePortal, defaultTheme } from 'react-admin';
import { Button } from '@mui/material';
import type { ComponentProps } from 'react';

import { dataProvider } from './dataProvider';
import { authProvider } from './authProvider';

import { DifficultyWordList, DifficultyWordCreate, DifficultyWordEdit } from './DifficultyWords';
import { InjuryList, InjuryCreate, InjuryEdit } from './Injuries';
import { SettingsList, SettingsCreate, SettingsEdit } from './Settings';
import { UserList, UserCreate, UserEdit } from './Users';
import { ExerciseList, ExerciseShow, ExerciseCreate, ExerciseEdit } from './Exercises';

const CustomAppBar = () => (
    <AppBar>
        <TitlePortal />
        <div style={{ flex: 1 }} /> 
        <Button 
            color="inherit" 
            href="/" 
            style={{ 
                textTransform: 'none', 
                fontWeight: 'bold', 
                fontSize: '15px',
                backgroundColor: 'rgba(255, 255, 255, 0.1)',
                padding: '6px 16px', 
                borderRadius: '8px'
            }}
        >
            ← Вернуться на сайт
        </Button>
    </AppBar>
);

const CustomLayout = (props: ComponentProps<typeof Layout>) => <Layout {...props} appBar={CustomAppBar} />;

const customTheme = {
    ...defaultTheme,
    palette: {
        mode: 'light' as const,
        primary: { main: '#2563eb' },
        secondary: { main: '#10b981' },
        background: { default: '#f9fafb', paper: '#ffffff' },
    },
    shape: {
        borderRadius: 12,
    },
    typography: {
        fontFamily: 'inherit',
    },
    components: {
        ...defaultTheme.components,
        MuiButton: {
            styleOverrides: {
                root: { textTransform: 'none' as const, fontWeight: 600 },
            },
        },
        MuiPaper: {
            styleOverrides: {
                root: { boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1)' },
            },
        },
    },
};

const AdminApp = () => (
  <Admin 
    dataProvider={dataProvider} 
    authProvider={authProvider}
    layout={CustomLayout} // <-- Подключаем кастомный Layout
    theme={customTheme}   // <-- Подключаем красивую тему
    requireAuth
  >
    <Resource 
      name="exercises" 
      list={ExerciseList} 
      show={ExerciseShow}
      create={ExerciseCreate}
      edit={ExerciseEdit}
      options={{ label: 'Все упражнения' }} 
    />
    <Resource 
      name="difficulty-words" 
      list={DifficultyWordList} 
      edit={DifficultyWordEdit} 
      create={DifficultyWordCreate} 
      options={{ label: 'Слова сложности' }} 
    />
    <Resource 
      name="injuries" 
      list={InjuryList} 
      edit={InjuryEdit} 
      create={InjuryCreate} 
      options={{ label: 'Травмы' }} 
    />
    <Resource 
      name="settings" 
      list={SettingsList} 
      edit={SettingsEdit} 
      create={SettingsCreate} 
      options={{ label: 'Веса алгоритма' }} 
    />
    <Resource 
      name="users" 
      list={UserList} 
      edit={UserEdit} 
      create={UserCreate} 
      options={{ label: 'Пользователи' }} 
    />
  </Admin>
);

export default AdminApp;